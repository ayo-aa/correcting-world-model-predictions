"""Test whether the first three observed video discrepancies predict episode failure.

World-Coherent Decoding, section 4.2, motivates an early diagnostic.
Use measured RGB discrepancies here because the old Praxis archive saves
decoded predictions. Compare with persistence and the model's own motion.
Every comparison keeps the two tasks separate at the ranking stage.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

import reliability_capture as archive
from reliability_capture import TIMES, sha
from loop_plan import ORIGINS

DRAWS = 50000
SEED = 316592
FIRST = 3
START = (0, 21, 45)
KEYS = ("loss", "persistence", "movement", "post")
TAGS = ("both", "exterior", "wrist")
PRIMARY = "loss_both"


def plan(root):
    directory = root/"reliability-analysis"
    directory.mkdir(exist_ok=True)
    protocol = dict(inspiration="https://arxiv.org/html/2609.02159v1#S4.SS2",
        scope="H100 episode association. This uses RGB errors and all 88 previously seen episodes.",
        times=TIMES, starts=START, tasks=ORIGINS, seed=SEED, draws=DRAWS,
        comparison="First three proposals. Average raw MSE across views and times per proposal. "
                   "Log1p transform, standardize per task and call index, then average the three scores.",
        primary="Average within-task AUC for ranking failure above success by video forecast error.",
        summary="Count failures in the four equal groups by discrepancy within task.",
        inference="Resample paired layout identifiers. Permute outcome vectors across the layout identifiers.",
        control="Use actual change since the start, forecast change, each camera, and a one-step timing shift.",
        dependence="Two observed tasks. All inferences condition on these tasks and the error scale.",
        limitations="Visual discrepancy is a diagnostic after execution. It does not identify a cause of failure.",
        hashes={k: sha(Path(__file__).with_name(k)) for k in ("reliability_capture.py", "reliability_early.py")})
    s = json.dumps(protocol, indent=1, sort_keys=True)+"\n"
    path = directory/"early-plan.json"
    if path.exists() and path.read_text() != s:
        raise ValueError("Changed early scoring protocol")
    if not path.exists():
        path.write_text(s)
    return sha(path)


def read(root):
    expected = json.loads((root/"audit/audit.json").read_text())["episodes"]
    if len(expected) != 88 or len({d["name"] for d in expected}) != 88:
        raise ValueError("Require the full set of episodes")
    for m in expected:
        name = m["name"]+".npz"
        with np.load(root/"reliability"/name, allow_pickle=False) as f, np.load(
                root/"audit"/name, allow_pickle=False) as ref:
            if (str(f["source"]) != sha(root/"tapes"/name) or str(f["code"]) != sha(archive.__file__)
                    or json.loads(str(f["info"])) != m or json.loads(str(ref["metadata"])) != m):
                raise ValueError("Changed H100 input")
            if not m["passed"] or m["maximum_error"] != 0. or m["task"] not in ORIGINS:
                raise ValueError("Missing simulator verification")
            if m["first_success"] is not None and m["first_success"] <= START[-1]+max(TIMES)+1:
                raise ValueError("Episode has already succeeded")
            np.testing.assert_array_equal(f["times"], TIMES)
            for k in ("call", "tick", "seed"):
                np.testing.assert_array_equal(f[k], ref[k])
            np.testing.assert_array_equal(f["tick"][:FIRST], START)
            np.testing.assert_array_equal(f["now"], ref["start"])
            for k, r in (("guess", "imagined"), ("before", "observed")):
                assert TIMES[0] == ref["horizons"][0]
                np.testing.assert_array_equal(f[k][:, 0], ref[r][:, 0])
            for k in KEYS:
                x = f[k]
                if x.shape != (m["eligible"], len(TIMES), 2) or (x < 0.).any() or not np.isfinite(x).all():
                    raise ValueError("Invalid discrepancy")
            yield m, {k: f[k] for k in f.files if k not in ("source", "info", "code")}


def quantities(x):
    """Shape is task, layout, proposal, frame, camera."""
    if (x.ndim != 5 or x.shape[2:] != (FIRST, len(TIMES), len(TAGS)-1)
            or not np.isfinite(x).all() or (x < 0.).any()):
        raise ValueError("Require a complete early period")
    scores = {}
    for i, key in enumerate(TAGS):
        z = x if not i else x[..., i-1:i]
        error = np.log1p(z.mean((-1, -2)))
        sd = error.std(axis=1, keepdims=True)
        scores[key] = ((error-error.mean(axis=1, keepdims=True))/sd.clip(1.e-10)).mean(-1)
    return scores


def auc(pred, failure, weights):
    """Compute task AUC for a set of layout multiplicities with exact ties."""
    if pred.shape != failure.shape or failure.dtype != bool or pred.ndim != 2:
        raise ValueError("Align predictions and outcomes")
    gap = pred[:, :, None]-pred[:, None, :]
    credit = ((gap > 0.)+.5*(gap == 0.))*failure[:, :, None]*(~failure[:, None, :])
    p = weights@failure.T
    d = p*(weights.sum(1, keepdims=True)-p)
    a = np.stack([(weights@c*weights).sum(1) for c in credit], axis=1)
    return np.divide(a, d, out=np.full(a.shape, np.nan), where=d > 0.)


def probability(pred, failure, draws):
    """Two-sided permutation test on equally weighted per-task AUC."""
    r = rankdata(pred, axis=1, method="average")
    n = failure.sum(1)
    if np.any((n == 0) | (n == failure.shape[1])):
        raise ValueError("Both classes required")
    offset = n*(n+1)/2
    denom = n*(failure.shape[1]-n)
    original = (((r*failure).sum(1)-offset)/denom).mean()
    permuted = sum((failure[i, draws]@r[i]-offset[i])/denom[i] for i in range(len(n)))/len(n)
    p = (1+np.sum(np.abs(permuted-.5) >= abs(original-.5)-1.e-12))/(len(draws)+1)
    return float(original), float(p)


def summarize(scores, failure):
    n = failure.shape[1]
    if n % 4 or any(s.shape != failure.shape for s in scores.values()):
        raise ValueError("Need a balanced set of layout IDs")
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(n, np.ones(n)/n, size=DRAWS).astype(float)
    permutations = np.argsort(rng.random((DRAWS, n)), axis=1)
    samples, result = {}, {}
    for key, score in scores.items():
        q = np.argsort(score, axis=1, kind="stable")
        sorted_score = np.take_along_axis(score, q, axis=1)
        bins = np.take_along_axis(failure, q, axis=1).reshape(len(q), 4, n//4).sum(-1)
        observed = auc(score, failure, np.ones((1, n)))[0]
        outcomes = auc(score, failure, weights)
        samples[key] = outcomes.mean(1)
        stat, p = probability(score, failure, permutations)
        np.testing.assert_allclose(stat, observed.mean(), atol=1.e-12)
        ci = np.nanpercentile(outcomes, [2.5, 97.5], axis=0).T.tolist()
        result[key] = dict(auc=stat, interval=np.nanpercentile(samples[key], [2.5, 97.5]).tolist(),
            per_task=observed.tolist(), per_task_interval=ci, p=p, quartiles=bins.tolist(),
            n_valid=int(np.isfinite(samples[key]).sum()), ties=int((np.diff(sorted_score, axis=1)==0).sum()))
    for key in scores:
        delta = samples[PRIMARY]-samples[key]
        result[key]["difference"] = result[PRIMARY]["auc"]-result[key]["auc"]
        result[key]["difference_interval"] = np.nanpercentile(delta, [2.5, 97.5]).tolist()
    return result


def report(root):
    protocol = plan(root)
    data = {(m["task"], m["scene"]): (m, z) for m, z in read(root)}
    scenes = sorted({s for t, s in data})
    if len(scenes) != 44 or len(data) != 88:
        raise ValueError("Expected task pairs at 44 scene IDs")
    rows = [[data[t, s] for s in scenes] for t in ORIGINS]
    failure = np.array([[not r[0]["success"] for r in task] for task in rows])
    x = {k: np.array([[r[1][k][:FIRST] for r in task] for task in rows]) for k in KEYS}
    scores = {k+"_"+name: v for k, z in x.items() for name, v in quantities(z).items()}
    report = summarize(scores, failure)
    dest = root/"reliability-analysis"
    np.savez_compressed(dest/"early.npz", failure=failure, tasks=ORIGINS, scenes=scenes,
                        spec=protocol, **scores, **x)
    counts = dict(tasks=ORIGINS, scenes=scenes, failures=failure.sum(1).tolist(),
                  calls=sum(len(r[1]["call"]) for task in rows for r in task))
    out = dict(spec=protocol, statistics=report, counts=counts)
    (dest/"early.json").write_text(json.dumps(out, indent=1, allow_nan=False)+"\n")
    print(counts)
    for k, v in report.items():
        print(k, np.round([v["auc"], *v["interval"], v["p"]], 4), v["quartiles"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--plan", action="store_true")
    args = p.parse_args()
    print(plan(args.root))
    if not args.plan:
        report(args.root)
