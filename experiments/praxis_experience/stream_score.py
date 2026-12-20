"""Check held-out predictions for actual movements from a common initial state.

The primary metric takes the root of the mean squared Euclidean error in
predicted differences between alternative XY paths. A second measure compares
decisions for 121 possible position goals. The specified goals depend solely
on the supplied starting command path. They never use evaluation outcomes.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import json
from pathlib import Path
import numpy as np

from calibration_stream import response
from loop_plan import sha
from stream_policy import get_plan, METHODS, OPTIONS, CONTRASTS
from stream_worlds import CONDITIONS, QUERY, identity, alternatives, SPANS

LABELS = METHODS[:-len(OPTIONS)]+("uniform", "shuffled")
SCORES = ("effect_rms", "effect_mm", "final_effect_rms", "hand_mm", "final_hand_mm",
          "base_hand_mm", "regret_mm", "selected_distance_mm", "best_distance_mm", "wrong_fraction")
GROUPS = {"familiar": (1, 2, 3, 4), **{label: (j,) for j, label in enumerate(CONDITIONS)}}


def goals(requested):
    x = np.linspace(-50., 50., 11)
    points = np.stack(np.meshgrid(x, x), -1).reshape(-1, 2)
    return points + requested[0, -1, :2]*1000.


def choices(paths, observed, target):
    """Select the closest predicted hand position for each previously unseen target."""
    truth = np.linalg.norm(observed[:, :, None, -1]-target[None, None], axis=-1)
    dist = np.linalg.norm(paths[:, :, :, None, -1]-target[None, None, None], axis=-1)
    ix = np.argmin(dist, axis=2)
    selected = np.take_along_axis(truth, ix, axis=1)
    best = np.broadcast_to(truth.min(axis=1)[:, None], selected.shape)
    regret = selected-best
    assert regret.min() >= -1.e-10
    return [a.mean(-1) for a in (regret, selected, best, regret > 1.e-8)]


def score_case(model, beta, start, commands, measured):
    u = commands[:, :, :12]
    base, grad = map(np.stack, zip(*(response(model, start, a) for a in u), strict=True))
    pred = base[None, None]+np.einsum("qtij,fsj->fsqti", grad, beta)
    actual = 1000.*measured[..., :2].astype(float)
    error = pred-actual[:, None]
    pairs = error[:, :, 1::2]-error[:, :, 2::2]
    sq = np.square(pairs).sum(-1)
    total = np.linalg.norm(error, axis=-1)
    result = np.stack([sq.mean((2, 3)), np.sqrt(sq).mean((2, 3)), sq[..., -1].mean(2),
        total[:, :, 1:].mean((2, 3)), total[:, :, 1:, -1].mean(2), total[:, :, 0].mean(2),
        *choices(pred, actual, goals(commands))], axis=-1)
    assert result.shape == (*beta.shape[:2], len(SCORES)) and np.isfinite(result).all()
    return result


def shuffled(names, choices):
    """Preserve the frequency of every experiment for a given initial proposal.

    Each familiar group spans four mechanisms for every matching setting.
    For each unfamiliar mechanism separately, average over identical commands.
    This is an offline negative control with exact permutation expectations.
    """
    out = np.zeros((*choices.shape, 10))
    for name in np.unique(names):
        ids = np.flatnonzero(names == name)
        for group in ((0,), GROUPS["familiar"], (5,), (6,), (7,)):
            ii = np.ix_(ids, group)
            probs = np.bincount(choices[ii].ravel(), minlength=11)[1:]
            out[ii] = probs/probs.sum()
    np.testing.assert_allclose(out.sum(-1), 1.)
    return out


def additional(v, probes, names):
    i = METHODS.index("active")
    picks = probes[:, :, i, 1]
    assert np.all((picks >= 1) & (picks <= 10))
    options = v[:, :, -len(OPTIONS):]
    for method in ("fixed", "precommit", "active", "active_dense", "uncertain", "information", "absolute"):
        ix = METHODS.index(method)
        a = probes[:, :, ix, 1]
        valid = options[np.arange(len(v))[:, None], np.arange(v.shape[1])[None], a-1]
        np.testing.assert_array_equal(v[:, :, ix], valid)
    weights = shuffled(names, picks)
    expected = np.einsum("nfk,nfkj->nfj", weights, options)
    return np.concatenate((v[:, :, :-len(OPTIONS)], options.mean(2, keepdims=True),
                           expected[:, :, None]), axis=2)


def aggregate(x, name):
    return np.sqrt(x) if name.endswith("_rms") else x


@lru_cache(maxsize=8)
def counts(n, draws=20000):
    g = np.random.default_rng(1588841+n)
    return g.multinomial(n, np.ones(n)/n, size=draws)/n


def bootstrap(values, groups, field):
    labels, inv, size = np.unique(groups, return_inverse=True, return_counts=True)
    if size.min() != size.max():
        raise ValueError("Unbalanced groups")
    x = np.stack([values[inv == i].mean(axis=0) for i in range(len(labels))])
    av = aggregate(x.mean(0), field)
    ix, iy = zip(*((LABELS.index(a), LABELS.index(b)) for a, b in CONTRASTS), strict=True)
    mean = aggregate(np.einsum("si,ij->sj", counts(len(labels)), x), field)
    lo, hi = np.quantile(mean[:, ix]-mean[:, iy], [.025, .975], axis=0)
    d = x[:, ix]-x[:, iy]
    return {a+"-to-"+b: dict(estimate=float(av[ix[j]]-av[iy[j]]), bounds=[float(lo[j]), float(hi[j])],
            wins=int(np.sum(d[:, j] > 1.e-10)), losses=int(np.sum(d[:, j] < -1.e-10)), n=len(labels))
            for j, (a, b) in enumerate(CONTRASTS)}


def summarize(v, ids, probes, names, tasks, seeds, full=False):
    blocks = v[:, ids].mean(axis=1)
    means, uncertainty = {}, {}
    for j, key in enumerate(SCORES):
        vals = blocks[:, :, j]
        means[key] = dict(zip(LABELS, aggregate(vals.mean(0), key).tolist(), strict=True))
        if key in ("effect_rms", "hand_mm", "regret_mm"):
            uncertainty[key] = {"settings": bootstrap(vals, seeds, key)}
            if full:
                for name, groups in (("source", names), ("task", tasks)):
                    uncertainty[key][name] = bootstrap(vals, groups, key)
    rows = probes[:, ids, :, 1]
    selections = {}
    for item in ("precommit", "fixed", "active", "active_dense", "uncertain", "information", "absolute"):
        choice = rows[:, :, METHODS.index(item)]
        selections[item] = dict(counts=np.bincount(choice.ravel(), minlength=11)[1:].tolist(),
            different_from_active=int(np.sum(choice != rows[:, :, METHODS.index("active")])))
    return dict(cases=int(len(v)*len(ids)), mean=means, paired=uncertainty, selection=selections)


def lock(plan):
    get_plan(plan)
    path = plan/"locked.json"
    content = dict(plan=sha(plan/"plan.json"), score=sha(__file__), effects="Right-left, forward-back, yaw +/-25 degrees",
        goals="121 requested positions within +/-50 mm in x and y, centered on the proposed nominal endpoint",
        scoring="XY Euclidean distance in mm and regret relative to the best of seven commands for each goal",
        primary="All three pairwise XY effects across all 24 times under four familiar changes",
        controls="Precommit, development-fixed, pooled Gaussian, routine, repeat, uniform, matched permutation",
        confidence="Equal-weight paired resampling within the primary set. Recompute each RMS after averaging.",
        held="Unchanged, radial, anisotropic and delayed mixed targets are separate secondary evaluations",
        sensitivity="Assume 0.7 mm sensor noise with the same observations, alongside the 1.4 mm primary scale")
    data = json.dumps(content, indent=2, sort_keys=True)+"\n"
    if path.exists() and path.read_text() != data:
        raise ValueError("Changed protocol")
    path.write_text(data)
    print(sha(path))


def main(root, plan, source, out):
    spec, model, _ = get_plan(plan)
    path = source/"experience.npz"
    with np.load(path, allow_pickle=False) as f:
        mode, sigma = str(f["mode"]), float(f["sigma"])
        seeds, names, probes, beta, hashes = (f[k] for k in ("seeds", "names", "probes", "beta", "hashes"))
        assert str(f["design"]) == sha(plan/"plan.json")
        np.testing.assert_array_equal(f["coefficients"], model)
        np.testing.assert_array_equal(f["methods"], METHODS)
        np.testing.assert_array_equal(f["conditions"], CONDITIONS)
        np.testing.assert_array_equal(seeds, SPANS[mode])
    if mode == "test":
        frozen = json.loads((plan/"locked.json").read_text())
        assert frozen["score"] == sha(__file__) and frozen["plan"] == sha(plan/"plan.json")
    folder = {"development": "stream-dev", "test": "stream-test", "check": "stream-check"}[mode]
    values, tasks, layouts = [], [], []
    for i, seed in enumerate(seeds):
        name, _, task, scene = identity(int(seed), mode)
        assert name == names[i] and task != name.rsplit("-", 1)[0]
        item = root/folder/f"history-{seed}.npz"
        assert sha(item) == hashes[i]
        with np.load(item, allow_pickle=False) as f:
            assert task == str(f["task"]) and scene == int(f["scene"])
            assert not np.any(f["query_flags"])
            np.testing.assert_array_equal(f["labels"], QUERY)
            q = f["query"]
            np.testing.assert_allclose(q, alternatives(q[0]), atol=1.e-12, rtol=0.)
            values.append(score_case(model, beta[i], f["pose"], q, f["measured"]))
        tasks.append(task)
        layouts.append(scene)
    rows = np.stack(values)
    tasks = np.asarray(tasks)
    scores = additional(rows, probes, names)
    groups = {k: summarize(scores, ids, probes, names, tasks, seeds, full=k=="familiar")
              for k, ids in GROUPS.items()}
    out.mkdir(exist_ok=False)
    result = dict(protocol=sha(plan/"plan.json"), mode=mode, source=sha(path), code=sha(__file__),
        sigma=sigma, noise=spec["sensor"], cases=len(seeds), tasks=len(set(tasks)), train=len(spec["train"]),
        methods=LABELS, fields=SCORES, conditions=CONDITIONS, groups=groups)
    (out/"summary.json").write_text(json.dumps(result, allow_nan=False, indent=1)+"\n")
    np.savez_compressed(out/"paired.npz", labels=LABELS, values=scores, options=rows[:, :, -len(OPTIONS):],
                        task=tasks, scene=layouts, names=names, seeds=seeds, fields=SCORES, conditions=CONDITIONS)
    print(mode, sigma, scores.shape)
    print("Familiar", groups["familiar"]["mean"]["effect_rms"])
    print(groups["familiar"]["paired"]["effect_rms"]["settings"]["precommit-to-active"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("source", type=Path, nargs="?")
    parser.add_argument("out", type=Path, nargs="?")
    parser.add_argument("--lock", action="store_true")
    a = parser.parse_args()
    if a.lock:
        lock(a.plan)
    else:
        main(a.root, a.plan, a.source, a.out)
