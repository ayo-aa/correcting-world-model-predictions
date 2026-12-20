"""Verify every reported video rank statistic with cumulative integer counts.

Some numeric libraries on macOS raise floating point warnings for a matrix
product with small finite arrays. Count concordant pairs in score order using
integer arithmetic and recompute every randomization and bootstrap statistic.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from reliability_early import DRAWS, SEED, PRIMARY


def count_ordered(scores, failures, weights):
    """Calculate the probability that a failure ranks above a success."""
    if (scores.ndim != 1 or failures.dtype != bool or weights.dtype.kind != "i" or
            np.any(weights < 0) or not np.isfinite(scores).all()):
        raise ValueError("Require a finite score and nonnegative integer counts")
    order = np.argsort(scores, kind="stable")
    boundaries = np.flatnonzero(np.r_[True, np.diff(scores[order]) != 0.])
    def grouped(flag):
        return np.add.reduceat((weights*flag)[:, order], boundaries, axis=1, dtype=np.int64)
    fail, good = grouped(failures), grouped(~failures)
    lower = np.cumsum(good, axis=1)-good
    pairs = np.sum(fail*(2*lower+good), axis=1)
    denom = 2*good.sum(1)*fail.sum(1)
    if np.any(pairs > denom):
        raise ArithmeticError("More concordant pairs than available")
    result = np.full(len(pairs), np.nan)
    valid = denom > 0
    result[valid] = pairs[valid]/denom[valid]
    return result


def check(root, name):
    out = root/"reliability-analysis"
    info = json.loads((out/(name+".json")).read_text())
    with np.load(out/(name+".npz"), allow_pickle=False) as f:
        failure = f["failure"]
        scores = {k: f[k] for k in info["statistics"]}
    n = failure.shape[1]
    rng = np.random.default_rng(SEED)
    replicates = rng.multinomial(n, np.ones(n)/n, size=DRAWS)
    permutations = np.argsort(rng.random((DRAWS, n)), axis=1)
    ones = np.ones((1, n), dtype=np.int64)
    weights = np.concatenate([ones, replicates])
    samples = {}
    for k, score in scores.items():
        rows, perms, groups = [], [], []
        for s, y in zip(score, failure, strict=True):
            rows.append(count_ordered(s, y, weights))
            perms.append(count_ordered(s, y[permutations], ones))
            groups.append(y[np.argsort(s, kind="stable")].reshape(4, -1).sum(1))
        data = np.stack(rows)
        auc = data[:, 0].mean()
        resampled = data[:, 1:].mean(0)
        p = (1+np.sum(abs(np.mean(perms, axis=0)-.5) >= abs(auc-.5)-1.e-12))/(DRAWS+1)
        def compare(field, value):
            np.testing.assert_allclose(info["statistics"][k][field], value,
                                       rtol=0., atol=1.e-14, err_msg=k+" "+field)
        compare("auc", auc)
        compare("interval", np.nanpercentile(resampled, [2.5, 97.5]))
        compare("per_task", data[:, 0])
        compare("per_task_interval", np.nanpercentile(data[:, 1:], [2.5, 97.5], axis=1).T)
        compare("n_valid", int(np.isfinite(resampled).sum()))
        compare("quartiles", groups)
        compare("p", p)
        samples[k] = resampled
        print(k, round(auc, 5), "p", round(p, 5), flush=True)
    for k, value in samples.items():
        interval = np.nanpercentile(samples[PRIMARY]-value, [2.5, 97.5])
        np.testing.assert_allclose(interval, info["statistics"][k]["difference_interval"],
                                   rtol=0., atol=1.e-14)
    print("Verified", len(samples), "statistics with", DRAWS, "draws in each procedure")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("target", choices=("early", "latent"))
    args = ap.parse_args()
    check(args.root, args.target)
