"""Use fresh orders to dissect a mixed schedule of fixed and chosen actions.

The two mandatory movements in each block are identical across methods.
An offline reallocation of the free actions preserves their frequencies by
training task while changing which state receives each experiment. Compare
ordinary uncertainty across evaluation units with variation that also
resamples complete training runs. Both intervals condition on the same
training scenes.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import json

import numpy as np

import continuation_inquiry as query
import continuation_learning as model
import inquiry_controls as controls
import inquiry_diversity as diversity
from continuation_score import sha, check, visible, training, measure, METRICS
from response_data import subset
from response_score import grouped, describe
from response_memory import objectives, distances_to_goal

SEEDS = tuple(map(int, np.random.default_rng(19583).choice(np.arange(2100000, 4000000), 24, replace=False)))
NAMES = ("random", "prior", "camera", "video", "motion", "permuted", "alternate", "uniform")
PAIRS = (("random", "video"), ("prior", "video"), ("camera", "video"), ("motion", "video"),
         ("permuted", "video"), ("alternate", "video"), ("uniform", "video"),
         ("random", "camera"), ("random", "permuted"), ("camera", "motion"))


def plan(root):
    p = root/"mixed-sequence.json"
    body = dict(previous=diversity.freeze(root), code=sha(__file__), seeds=SEEDS, names=NAMES,
                comparisons=PAIRS, primary="Mixed prior minus mixed video on signed action effect error.",
                data="Predictors use observed history and commands. Video, prior and permuted schedules use imagined motion discrepancy.",
                outcomes="The prior assumes earlier forecasts are exact. Adaptive versions read the selected outcome.",
                diagnostic="Permute the adaptive part of the completed schedule within tasks. Mandatory rows stay fixed.",
                uncertainty="Resample 24 training orders and evaluation groups independently 20000 times.",
                selection="Secondary method from an earlier exploratory comparison. The same evaluation scenes recur.")
    text = json.dumps(body, indent=2, sort_keys=True)+"\n"
    if not p.exists():
        p.write_text(text)
    if p.read_text() != text:
        raise ValueError("Different comparison")
    return sha(p)


def actions(a, tasks, scenes, read, seed):
    order, _ = query.episodes(tasks, scenes, seed)
    assert len(order) % 4 == 0
    pos = order.reshape(-1, 4)
    forced, free = pos[:, :2].ravel(), pos[:, 2:].ravel()
    fixed = query.fixed(a, order, seed)
    b = controls.alternatives(a, np.arange(len(order)))
    result = {}
    for name in ("random", "prior", "camera", "video", "motion"):
        arm = b[name if name in ("camera", "motion") else "contrast"]
        mode = name if name in ("random", "prior") else "seen"
        result[name] = diversity.constrained(arm, order, read, "half-"+mode, seed)
    result["permuted"] = result["video"].copy()
    j = controls.permute(tasks[free], seed)
    result["permuted"][free] = result["video"][free[j]]
    for z in result.values():
        np.testing.assert_array_equal(z[forced], result["video"][forced])
    result["alternate"], result["uniform"] = fixed["alternate"], fixed["random"]
    return result, free


def compare(train, test, seed, trees=model.TREES):
    a, b = visible(train), visible(test)
    assert set(train["scene"]).isdisjoint(test["scene"])
    x, z = (model.encode(model.blocks(r), "history") for r in (a, b))
    y, w, goal = train["displacement"], training(train), objectives(b)
    sched, free = actions(a, train["task"], train["scene"], lambda i, j: y[i, j].copy(), seed)
    ids = np.arange(len(x))
    scores = {}
    for name, j in sched.items():
        features = model.join(x, model.changes(a, ids, j))
        labels = model.response(y[ids, j], a["request"][ids, j, -1])
        net = model.forest(seed, trees).fit(features, labels, sample_weight=w)
        pred = model.predict_pooled(net, b, z, True)
        cost = distances_to_goal(pred[:, None], goal)[:, 0]
        scores[name], _ = measure(test["displacement"], pred, cost, goal, test["flags"][:, :, 0])
    return dict(**scores, free=free, **{"action_"+k: v for k, v in sched.items()})


def crossed_interval(a, seed=2743, repetitions=20000):
    """Input is training orders by independent evaluation groups by metrics."""
    n, g, d = a.shape
    rng = np.random.default_rng(seed)
    left = rng.multinomial(n, np.ones(n)/n, size=repetitions)/n
    right = rng.multinomial(g, np.ones(g)/g, size=repetitions)/g
    samples = np.empty((repetitions, d))
    for i in range(d):
        samples[:, i] = np.einsum("si,ij,sj->s", left, a[:, :, i], right)
    return np.quantile(samples, [.025, .975], axis=0).T


def stats(test, results):
    out = {}
    for m in ("effect", "decision", "keep", "carry", "arm", "grip", "original"):
        x = {k: v[:, :, METRICS.index(m)] for k, v in results.items()}
        for i, j in PAIRS:
            x[i+"__minus__"+j] = x[i]-x[j]
        s = describe(test, {k: v.mean(0) for k, v in x.items()})
        a = np.stack([grouped(test, v.T)[1].T for v in x.values()], axis=-1)
        for k, interval, series in zip(x, crossed_interval(a), a.mean(1).T, strict=True):
            np.testing.assert_allclose(series.mean(), s[k]["mean"])
            s[k].update(combined=interval.tolist(), per_order=series.tolist(),
                        positive_orders=int((series > 1.e-8).sum()))
        out[m] = s
    return out


def run(root, phase, batch):
    digest = plan(root)
    print(digest, flush=True)
    if phase == "plan":
        return
    with np.load(root/"archive.npz", allow_pickle=False) as f:
        p = dict(f)
    check(p, True)
    train = subset(p, p["split"] == "train")
    if phase == "held":
        with np.load(root/"cross.npz", allow_pickle=False) as f:
            p = dict(f)
        check(p, False)
    test = subset(p, p["split"] == ("held" if phase == "held" else "eval"))
    dest = root/("mixed-"+phase)
    dest.mkdir(exist_ok=True)
    if batch >= 0:
        for seed in SEEDS[batch*6:batch*6+6]:
            target = dest/f"order-{seed}.npz"
            if target.exists():
                with np.load(target, allow_pickle=False) as r:
                    assert int(r["seed"]) == seed and str(r["spec"]) == digest
                continue
            data = compare(train, test, seed)
            tmp = target.with_suffix(".partial")
            with tmp.open("xb") as f:
                np.savez_compressed(f, **data, spec=digest, seed=seed, metrics=METRICS)
            tmp.replace(target)
            print("Completed", seed, flush=True)
        return
    results = {k: [] for k in NAMES}
    for seed in SEEDS:
        with np.load(dest/f"order-{seed}.npz", allow_pickle=False) as r:
            assert int(r["seed"]) == seed and str(r["spec"]) == digest
            for k in results:
                results[k].append(r[k])
    data = stats(test, {k: np.stack(v) for k, v in results.items()})
    (dest/"statistics.json").write_text(json.dumps(data, indent=1, allow_nan=False)+"\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("phase", choices=("plan", "source", "held"))
    ap.add_argument("--batch", type=int, choices=range(-1, 4), default=-1)
    opt = ap.parse_args()
    run(opt.root, opt.phase, opt.batch)
