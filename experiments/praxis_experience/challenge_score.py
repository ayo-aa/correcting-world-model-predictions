"""Test corrections on unobserved movements and diagnose failures of transfer."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np

from challenge_model import design, MODELS, SMALL
from challenge_policy import (Calibration, records, forecast, TRIALS, LABELS, KEEP, SELECTION)
from challenge_worlds import SEEDS, FAMILIES, assignment, NEW
from loop_plan import sha
from stream_design import PRIMARY_STD
from stream_policy import get_plan
from stream_score import goals, choices, counts
from stream_worlds import QUERY, NOISE, support, alternatives
from tempo_memory import TRAIN

PROGRAMS = ("challenge_model.py", "challenge_worlds.py", "challenge_policy.py", "challenge_score.py",
            "stream_score.py")
NAMES = LABELS+("uniform", "permuted")
FIELDS = ("effect_rms", "hand_mm", "final_hand_mm", "regret_mm", "selected_distance_mm", "best_distance_mm")
GROUPS = {"familiar": (1, 2, 3, 4), "new": (8, 9, 10, 11), **{k: (i,) for i, k in enumerate(FAMILIES)}}
PAIRS = (("raw", "two_small"), ("two_small", "two"), ("two", "two_disagreement"),
         ("two_geometry", "two_disagreement"), ("two", "third_disagreement"),
         ("two_small", "third_disagreement_small"), ("third_disagreement_small", "third_disagreement"),
         ("third_disagreement_full", "third_disagreement"), ("third_disagreement_broad", "third_disagreement"),
         ("third_compact", "third_disagreement"), ("third_geometry", "third_disagreement"),
         ("third_uncertain", "third_disagreement"), ("permuted", "third_disagreement"),
         ("uniform", "third_disagreement"), ("third_fixed", "third_disagreement"),
         ("third_routine", "third_disagreement"), ("third_repeat", "third_disagreement"),
         ("three_pair", "third_disagreement"), ("three_spread", "third_disagreement"),
         ("three_axes", "third_disagreement"), ("third_disagreement", "two_spread"))


def protocol(root, out):
    get_plan(root/"stream-plan")
    files = {f: sha(Path(__file__).with_name(f)) for f in PROGRAMS}
    info = dict(source=files, base=sha(root/"stream-plan"/"plan.json"), settings=SEEDS["held"],
        histories=KEEP, alternative_models=MODELS, families=FAMILIES, novel=NEW, actual_noise=NOISE,
        assumed_noise=PRIMARY_STD, actions=QUERY, methods=NAMES, measures=FIELDS, comparisons=PAIRS,
        primary="A third experiment chosen by model disagreement versus the original prediction-risk criterion",
        condition="Direction-dependent stretch on fresh settings. This repeats a known failure with new draws.",
        outcome="RMS error of the three opposing XY contrasts over 24 ticks",
        additional="Average the four new stresses equally. Report each one and all four familiar settings.",
        mechanism="Compare the expanded and compact estimators on identical selected measurements",
        controls="Compare to a coverage rule, predictive uncertainty, fixed designs, routine and random exploration",
        choices="Seven actions and 121 position goals. Evaluate regret against the best available action.",
        grouping="Keep all contrasts and mechanisms together within each setting. Check by source and task.",
        alert="Mass of broad models exceeds 0.5. Empirical detection only, without a calibrated probability claim.",
        caution="All models are hand-specified families. An extended basis cannot establish unrestricted discovery.")
    out.mkdir(exist_ok=True, parents=True)
    file = out/"protocol.json"
    contents = json.dumps(info, indent=1, sort_keys=True, allow_nan=False)+"\n"
    if file.exists():
        if file.read_text() != contents:
            raise ValueError("The evaluation specification changed")
    else:
        file.write_text(contents)
    return sha(file)


def prior_data(root, mode, seed):
    """Return only previously executed movements and their provenance."""
    p = root/("challenge-"+mode)/f"trial-{seed}.npz"
    first, other, _, _ = assignment(mode, seed)
    if {first, other}.intersection(TRAIN):
        raise ValueError("Training overlap")
    moves, hashes = support(root, (first, other))
    with np.load(p, allow_pickle=False) as f:
        for k, value in (("code", sha(Path(__file__).with_name("challenge_worlds.py"))), ("seed", seed),
                         ("mode", mode), ("source", first), ("other", other), ("families", FAMILIES),
                         ("hashes", hashes)):
            np.testing.assert_array_equal(f[k], value)
        np.testing.assert_allclose(f["moves"], moves, rtol=0., atol=1.e-12)
        expected = np.random.default_rng([501589, seed]).normal(0., NOISE, (4, 36, 2))
        np.testing.assert_array_equal(f["noise"], expected)
        if np.any(f["support_flags"]):
            raise ValueError(f"Invalid support for {seed}")
        return f["start"], f["moves"], f["hand"], f["noise"], p, sha(p)


def query_data(p, source, mode, seed):
    first, _, task, layout = assignment(mode, seed)
    assert task != first.rsplit("-", 1)[0]
    assert source == sha(p)
    with np.load(p, allow_pickle=False) as f:
        assert str(f["task"]) == task and int(f["scene"]) == layout
        np.testing.assert_array_equal(f["labels"], QUERY)
        requested = f["query"]
        np.testing.assert_allclose(requested, alternatives(requested[0]), rtol=0., atol=1.e-12)
        if np.any(f["query_flags"]):
            raise ValueError(f"Invalid query for {seed}")
        return f["pose"], requested, f["measured"]


def evaluate(pred, measured, commands):
    observed = 1000.*measured[..., :2].astype(float)
    error = pred-observed[:, None]
    change = error[:, :, 1::2]-error[:, :, 2::2]
    squares = np.square(change).sum(-1).mean((2, 3))
    distance = np.linalg.norm(error[:, :, 1:], axis=-1)
    decision = choices(pred, observed, goals(commands))
    result = np.stack([squares, distance.mean((2, 3)), distance[..., -1].mean(2), *decision[:3]], axis=-1)
    assert np.isfinite(result).all()
    assert result.shape == (len(FAMILIES), len(TRIALS), len(FIELDS))
    return result


def one(root, out, mode, seed, coef, metric, spec):
    dest = out/f"scored-{seed}.npz"
    if dest.exists():
        with np.load(dest, allow_pickle=False) as f:
            assert str(f["protocol"]) == spec and int(f["seed"]) == seed
            assert str(f["source"]) == sha(root/("challenge-"+mode)/f"trial-{seed}.npz")
        return
    start, u, hand, noise, path, source = prior_data(root, mode, seed)
    planner = Calibration(coef, start, u, metric)
    memories = [records(planner, arm, noise) for arm in hand]
    probes, gains, rms, w, beta = map(np.stack, zip(*(row[0] for row in memories), strict=True))
    # No subsequent call can change a decision or fit a parameter.
    pose, commands, measured = query_data(path, source, mode, seed)
    query = design(coef, pose, commands)
    pred = np.stack([forecast(query, a, b) for _, a, b in memories])
    vals = evaluate(pred, measured, commands)
    with dest.with_suffix(".partial").open("wb") as f:
        np.savez_compressed(f, protocol=spec, seed=seed, mode=mode, source=source,
            probes=probes, gain=gains, residual=rms, probability=w, parameters=beta, scores=vals)
    dest.with_suffix(".partial").replace(dest)


def extra(values, probes, sources):
    """Permute choices within the same first two commands and study group."""
    x = values[:, :, len(LABELS):]
    assert x.shape[2] == 10
    col = LABELS.index("third_disagreement")
    j = probes[:, :, col, 1]
    k = probes[:, :, col, 2]
    ii = np.arange(len(values))[:, None]
    jj = np.arange(len(FAMILIES))[None]
    for label in ("third_compact", "third_geometry", "third_uncertain", "third_disagreement", "third_fixed"):
        a = LABELS.index(label)
        selected = probes[:, :, a, 2]
        np.testing.assert_array_equal(x[ii, jj, selected-1], values[:, :, a])
    shuffled = np.zeros_like(x[:, :, 0])
    blocks = np.zeros(k.shape, dtype=int)
    group = np.array([0, 1, 1, 1, 1, 2, 3, 4, 5, 5, 5, 5])
    for i, name in enumerate(sources):
        for z in range(len(FAMILIES)):
            eligible = ((sources[:, None] == name) & (j == j[i, z]) & (group[None, :] == group[z]))
            trials = k[eligible]
            blocks[i, z] = len(trials)
            shuffled[i, z] = x[i, z, trials-1].mean(0)
    assert blocks.min() > 0
    all_rows = np.concatenate([values[:, :, :len(LABELS)], x.mean(2, keepdims=True),
                               shuffled[:, :, None]], axis=2)
    return all_rows, blocks


def estimate(x, field, units):
    labels, ids, n = np.unique(units, return_inverse=True, return_counts=True)
    assert n.min() == n.max()
    v = np.stack([x[ids == i].mean(0) for i in range(len(labels))])
    # Use the same multiplicities for every policy in a resample.
    samples = np.einsum("si,ij->sj", counts(len(v)), v)
    av = v.mean(0)
    if field == "effect_rms":
        av, samples = np.sqrt(av), np.sqrt(samples)
    a, b = zip(*((NAMES.index(s), NAMES.index(t)) for s, t in PAIRS), strict=True)
    lo, hi = np.quantile(samples[:, a]-samples[:, b], [.025, .975], axis=0)
    diff = v[:, a]-v[:, b]
    return {s+"-to-"+t: dict(mean=float(av[a[j]]-av[b[j]]), bounds=[float(lo[j]), float(hi[j])],
            n=len(labels), wins=int(np.sum(diff[:, j] > 1.e-10)), losses=int(np.sum(diff[:, j] < -1.e-10)))
            for j, (s, t) in enumerate(PAIRS)}


def analyze(out, spec, mode):
    seeds = np.asarray(SEEDS[mode])
    names, _, tasks, layouts = map(np.asarray, zip(*(assignment(mode, int(s)) for s in seeds), strict=True))
    rows = []
    for seed in seeds:
        with np.load(out/f"scored-{seed}.npz", allow_pickle=False) as f:
            assert int(f["seed"]) == seed and str(f["protocol"]) == spec
            rows.append(tuple(f[k] for k in ("probes", "probability", "residual", "scores")))
    choices_, weights, residual, values = map(np.stack, zip(*rows, strict=True))
    v, strata = extra(values, choices_, names)
    np.testing.assert_allclose(weights.sum(axis=-1), 1., rtol=0., atol=1.e-12)
    np.savez_compressed(out/"paired.npz", values=v, names=names, tasks=tasks, layouts=layouts,
        seeds=seeds, families=FAMILIES, labels=NAMES, fields=FIELDS, keep=KEEP, models=MODELS,
        probes=choices_[:, :, :len(LABELS)], probe_names=LABELS, strata=strata, probability=weights,
        residual=residual, protocol=spec)
    report = {}
    for group, subset in GROUPS.items():
        z = v[:, subset].mean(1)
        mean = z.mean(0)
        mean[:, 0] = np.sqrt(mean[:, 0])
        tab = {k: dict(zip(NAMES, mean[:, j].tolist(), strict=True)) for j, k in enumerate(FIELDS)}
        overview = {}
        for k in SELECTION:
            p = choices_[:, subset, LABELS.index(k)]
            selected = p[:, :, 1 if k.startswith("two") else 2]
            overview[k] = np.bincount(selected.ravel(), minlength=11)[1:].tolist()
        rejection = {}
        for i, model in enumerate(KEEP):
            mass = weights[:, subset, i, SMALL:].sum(-1)
            rejection[model] = dict(count=int((mass > .5).sum()), broad=float(mass.mean()),
                median_rms=float(np.median(residual[:, subset, i])))
        paired = {}
        for field in ("effect_rms", "hand_mm", "regret_mm"):
            a = z[:, :, FIELDS.index(field)]
            paired[field] = dict(setting=estimate(a, field, seeds))
            if group in ("anisotropic", "new", "familiar"):
                paired[field].update(source=estimate(a, field, names), task=estimate(a, field, tasks))
        report[group] = dict(cases=len(seeds)*len(subset), mean=tab, paired=paired, choices=overview,
            alert=rejection, permutation_median_size=float(np.median(strata[:, subset])))
    result = dict(mode=mode, protocol=spec, groups=report)
    (out/"summary.json").write_text(json.dumps(result, indent=1, allow_nan=False)+"\n")
    for k in ("anisotropic", "new", "familiar"):
        print(k, report[k]["paired"]["effect_rms"]["setting"]["third_compact-to-third_disagreement"])


def main(root, out, mode, lock_only):
    spec = protocol(root, out)
    print("Protocol", spec, flush=True)
    if lock_only:
        return
    _, coef, g = get_plan(root/"stream-plan")
    for i, seed in enumerate(SEEDS[mode]):
        one(root, out, mode, seed, coef, g, spec)
        if (i+1) % 8 == 0:
            print("Finished", i+1, flush=True)
    analyze(out, spec, mode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--mode", choices=SEEDS, default="pilot")
    parser.add_argument("--lock", action="store_true")
    a = parser.parse_args()
    main(a.root, a.out, a.mode, a.lock)
