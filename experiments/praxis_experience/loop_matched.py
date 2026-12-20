"""Compare command errors under different calibrations on the very same plans.

The comparison uses every raw proposal from each primary run, including
late proposals after the two histories have diverged. Every controller
receives the same commands within a comparison. These calculations assess
the commanded target and cannot supply success under an unexecuted policy.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from calibration_map import inverse, transmit, FAMILIES
from loop_plan import PRIMARY, NEW_TASKS, bank, conditions, trials, sha

METHODS = ("raw", "constant", "single", "repeat", "anchor_fixed", "anchor_geometry", "anchor_active",
           "pair_fixed", "context", "pair_active", "ordinary", "oracle")
COMPARE = ("raw", "single", "repeat", "anchor_fixed", "anchor_geometry", "pair_fixed", "context", "ordinary")
REFERENCES = ("same_first", "raw", "anchor_active", "mean")
N = len(NEW_TASKS)


def command(poses, beta, truth):
    """Return the horizontal target error after the actuator in millimeters."""
    corrected = inverse(poses, beta)
    actual = transmit(corrected, truth)
    diff = np.linalg.norm(poses[:, :2]-actual[:, :2], axis=-1)
    return 1000.*diff


def score(case, b, path):
    p = {}
    for label in PRIMARY:
        with np.load(path/case.file(label), allow_pickle=False) as record:
            assert bool(record["finished"])
            estimate, physical = conditions(b, case, label)
            np.testing.assert_array_equal(estimate.parameters, record["estimate"])
            np.testing.assert_array_equal(physical.parameters, record["hidden"])
            p[label] = record["poses"][:, :12].copy()
            observed = np.linalg.norm(p[label][:, :2]-record["actual"][:, :2], axis=-1)*1000.
            np.testing.assert_allclose(command(p[label], estimate.parameters, physical.parameters), observed,
                                       atol=1.e-8, rtol=0.)
    np.testing.assert_array_equal(p["raw"][:21], p["anchor_active"][:21])
    j, i = FAMILIES.index(case.family), case.index
    out = {}
    for label in METHODS:
        name = "option_"+str(b["prior_choice"][i]) if label == "context" else label
        k = b["methods"].index(name)
        beta = b["beta"][i, j, k]
        v = {key: command(plan, beta, physical.parameters) for key, plan in p.items()}
        raw, active = [float(v[key].mean()) for key in PRIMARY]
        out[label] = dict(raw=raw, anchor_active=active, same_first=float(v["raw"][:21].mean()),
                         mean=.5*(raw+active), probes=b["probes"][i, j, k].tolist())
    return out


def stats(matrix):
    """Resample target tasks so each pair of layouts stays together."""
    if matrix.shape != (2, N, len(METHODS)) or not np.isfinite(matrix).all():
        raise ValueError("Require two complete rows per task")
    score = matrix.mean(0)
    rng = np.random.default_rng(50927)
    draws = rng.integers(0, N, (50000, N))
    result = {}
    def estimate(x):
        ci = np.quantile(x[draws].mean(1), [.025, .975])
        return dict(mean=float(x.mean()), interval=ci.tolist())
    for j, label in enumerate(METHODS):
        result[label] = estimate(score[:, j])
    for label in COMPARE:
        diff = matrix[:, :, METHODS.index(label)]-matrix[:, :, METHODS.index("anchor_active")]
        by_task = diff.mean(0)
        gain, loss = int((by_task > 1.e-8).sum()), int((by_task < -1.e-8).sum())
        result[label+"__minus__anchor_active"] = dict(**estimate(by_task),
                layouts_better=int((diff > 1.e-8).sum()), layouts_worse=int((diff < -1.e-8).sum()),
                tasks_better=gain, tasks_worse=loss, tasks_tied=N-gain-loss,
                p=float(binomtest(gain, gain+loss).pvalue) if gain+loss else 1.)
    return result


def analyze(root):
    folder = root/"loop"
    with (root/"loop-score/episodes.csv").open() as stream:
        audits = {(int(v["number"]), v["method"]): v for v in csv.DictReader(stream)}
    cases = [c for c in trials().values() if c.scope == "primary"]
    assert [c.task for c in cases] == list(NEW_TASKS)*2
    b = bank(root/"loop-input")
    evidence = []
    for case in cases:
        pair = [audits[case.number, k] for k in PRIMARY]
        for k, audit in zip(PRIMARY, pair, strict=True):
            assert sha(folder/case.file(k)) == audit["source_sha"]
        values = score(case, b, folder)
        for k, audit in zip(PRIMARY, pair, strict=True):
            np.testing.assert_allclose(values[k][k], float(audit["target_mean_mm"]), atol=1.e-8)
        evidence.append(dict(number=case.number, task=case.task, scene=case.scene, calibration=case.origin,
            family=case.family, jobs=[int(r["job"]) for r in pair], success=[int(r["success"]) for r in pair],
            digests=[r["source_sha"] for r in pair], values=values))
    report = {}
    for ref in REFERENCES:
        matrix = np.array([[r["values"][k][ref] for k in METHODS] for r in evidence]).reshape(2, N, -1)
        report[ref] = stats(matrix)
        print(ref, *[(k, round(report[ref][k]["mean"], 3)) for k in METHODS])
    goal = "Mean horizontal error of the target supplied to the simulator after the imposed command change."
    digest = sha(root/"loop-protocol/protocol.json")
    result = dict(protocol=digest, code=sha(__file__), goal=goal, episodes=evidence, estimates=report)
    path = root/"loop-score/matched.json"
    path.write_text(json.dumps(result, indent=1, allow_nan=False)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    analyze(p.parse_args().root)
