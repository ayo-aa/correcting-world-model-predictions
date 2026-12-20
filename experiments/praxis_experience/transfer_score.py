"""Measure generated reaching actions against the same optimizer and earlier alternatives."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from challenge_score import GROUPS
from challenge_worlds import assignment
from loop_plan import sha
from stream_score import counts
from transfer_moves import (FAMILIES, METHODS, TARGETS, THRESHOLDS, SEEDS, RADIUS,
                            objective, freeze)

PAIRS = (("nominal", "two_small"), ("nominal", "third_disagreement"), ("constant", "third_disagreement"),
         ("two", "third_disagreement"), ("third_disagreement_small", "third_disagreement"),
         ("third_compact", "third_disagreement"), ("third_geometry", "third_disagreement"),
         ("three_pair", "third_disagreement"), ("three_spread", "third_disagreement"))


def recover(root, history, data, mode):
    _, spec = freeze(root, history, data, mode)
    entries, unique = [], 0
    ids = SEEDS[mode]
    for seed in ids:
        value = data/f"reach-{seed}.npz"
        prev = root/("challenge-"+mode)/f"trial-{seed}.npz"
        _, _, task, scene = assignment(mode, seed)
        with np.load(value, allow_pickle=False) as f, np.load(prev, allow_pickle=False) as z:
            assert str(f["protocol"]) == spec and str(f["source"]) == sha(prev)
            assert (int(f["seed"]), str(f["task"]), int(f["scene"])) == (seed, task, scene)
            targets = objective(seed, z["query"][0])
            np.testing.assert_array_equal(f["targets"], targets)
            dist = f["distance"]
            assert dist.shape == (len(FAMILIES), len(METHODS), len(TARGETS))
            assert np.isfinite(dist).all() and np.isfinite(f["predicted"]).all()
            assert np.max(np.linalg.norm(f["xy"], axis=-1)) <= RADIUS+1.e-8
            np.testing.assert_allclose(np.linalg.norm(f["achieved"]-targets, axis=-1), dist, atol=1.e-10)
            old = np.linalg.norm(1000.*z["measured"][:, :, None, -1, :2].astype(float)-targets, axis=-1)
            np.testing.assert_allclose(f["candidates"], old, atol=1.e-10)
            # Invalid simulator states require investigation, never silent deletion.
            if np.any(f["flags"]):
                raise ValueError(f"Inspect simulator diagnostics for seed {seed}")
            unique += int(f["executions"])
            entries.append((dist, old, f["xy"], f["predicted"], f["achieved"], targets))
    return (*map(np.stack, zip(*entries, strict=True)), unique, spec)


def intervals(x, ids):
    groups, inverse, size = np.unique(ids, return_inverse=True, return_counts=True)
    assert size.min() == size.max()
    vals = np.stack([x[inverse == i].mean(axis=0) for i in range(len(groups))])
    ix, iy = zip(*((METHODS.index(a), METHODS.index(b)) for a, b in PAIRS), strict=True)
    diff = vals[:, ix]-vals[:, iy]
    avg = diff.mean(0)
    bounds = np.quantile(np.einsum("si,ij->sj", counts(len(groups)), diff), [.025, .975], axis=0)
    return {a+"-to-"+b: dict(mean=float(avg[i]), bounds=bounds[:, i].tolist(), n=int(len(groups)),
           wins=int(np.sum(diff[:, i] > 1.e-8)), losses=int(np.sum(diff[:, i] < -1.e-8)))
           for i, (a, b) in enumerate(PAIRS)}


def summarize(dist, old, sources, tasks, detailed):
    # Input order is settings, mechanisms, actions and goals.
    best = old.min(axis=2)
    n = int(best.size)
    mean = dist.mean((1, 3))
    results = dict(cases=n, mean_mm=dict(zip(METHODS, mean.mean(0).tolist(), strict=True)),
                   best_of_seven_mm=float(best.mean()), thresholds={})
    if detailed:
        results["paired_mm"] = {key: intervals(mean, ids) for key, ids in
              (("settings", np.arange(len(mean))), ("sources", sources), ("tasks", tasks))}
    for threshold in THRESHOLDS:
        missed = best > threshold
        hits = dist <= threshold
        nominal = hits[:, :, METHODS.index("nominal")]
        labels = {}
        for j, name in enumerate(METHODS):
            h = hits[:, :, j]
            labels[name] = dict(hits=int(h.sum()), gained=int((h & ~nominal).sum()),
                 lost=int((~h & nominal).sum()), new=int((h & missed).sum()),
                 new_beyond_nominal=int((h & ~nominal & missed).sum()),
                 lost_among_missed=int((~h & nominal & missed).sum()),
                 lost_from_options=int((~h & ~missed).sum()))
            assert labels[name]["hits"] == labels[name]["gained"]-labels[name]["lost"]+int(nominal.sum())
        row = dict(missed_by_seven=int(missed.sum()), missed_by_seven_and_nominal=int((missed & ~nominal).sum()),
                   labels=labels)
        if detailed and threshold == 5.:
            row["paired"] = intervals(1.-hits.mean((1, 3)), np.arange(len(mean)))
        results["thresholds"][str(int(threshold))] = row
    return results


def main(root, history, data, mode, out):
    dist, old, xy, predicted, reached, goals, unique, spec = recover(root, history, data, mode)
    ids = SEEDS[mode]
    sources, _, tasks, layouts = map(np.asarray, zip(*(assignment(mode, i) for i in ids), strict=True))
    groups = {}
    for label, subset in GROUPS.items():
        a, b = dist[:, subset], old[:, subset]
        groups[label] = {scope: summarize(a[..., sl], b[..., sl], sources, tasks, scope == "opposing")
                         for scope, sl in (("opposing", slice(1, 3)), ("original", slice(0, 1)))}
    report = dict(protocol=spec, scorer=sha(__file__), groups=groups, mode=mode, unique=unique,
                  settings=len(ids), placements=len(layouts), tasks=len(np.unique(tasks)))
    out.mkdir(exist_ok=False)
    (out/"summary.json").write_text(json.dumps(report, indent=1, allow_nan=False)+"\n")
    np.savez_compressed(out/"paired.npz", source=sources, task=tasks, scene=layouts, seeds=ids,
         families=FAMILIES, methods=METHODS, labels=TARGETS, distance=dist, candidates=old, adjustment=xy,
         expected=predicted, actual=reached, targets=goals, protocol=spec)
    print("Unique executions", unique)
    for key in ("new", "anisotropic", "familiar"):
        g = groups[key]["opposing"]
        print(key, g["cases"], g["paired_mm"]["settings"]["nominal-to-third_disagreement"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("history", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--mode", choices=SEEDS, default="held")
    a = p.parse_args()
    main(a.root, a.history, a.data, a.mode, a.out)
