"""Average over every matched exchange and check the original outcomes."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np

from matched_moves import GROUP, NEW, donors, freeze, sha, assignment, SEEDS


def assemble(root, data):
    prev, _, spec = freeze(root, data)
    groups = donors(root, prev)
    rows, fixed = [], []
    count = 0
    for first, group in groups.items():
        a, b = [], []
        for seed in sorted({s for s, _, _ in group}):
            with np.load(data/f"test-{seed}.npz", allow_pickle=False) as f:
                assert str(f["spec"]) == spec and int(f["seed"]) == seed and str(f["origin"]) == first
                assert str(f["source"]) == sha(root/"challenge-held"/f"trial-{seed}.npz")
                np.testing.assert_array_equal(f["choices"][f["inverse"]], [ids for _, _, ids in group])
                np.testing.assert_array_equal(f["own"], np.arange(4)+4*len(a))
                a.append(f["distance"])
                b.append(f["fixed"])
                count += int(f["executions"])
        rows.append(np.concatenate(a))
        fixed.append(np.concatenate(b))
    y, z = np.stack(rows), np.stack(fixed)
    assert y.shape == (24, GROUP, GROUP, 2) and z.shape == (24, GROUP, 2)
    assert np.isfinite(y).all() and np.isfinite(z).all()
    return y, z, spec, count


def summarize(y, z, threshold=None):
    g, n = y.shape[:2]
    loss = (lambda a: a.mean(-1)) if threshold is None else (lambda a: (a > threshold).mean(-1))
    matrix = loss(y)
    original = matrix.diagonal(axis1=1, axis2=2)
    alternative = matrix.mean(axis=2)
    fixed = loss(z)
    d = alternative-original
    rng = np.random.default_rng(1820)
    b = rng.integers(0, g, (50000, g))
    def comparison(diff):
        means = diff.mean(1)
        return dict(estimate=float(means.mean()), interval=np.quantile(means[b].mean(1), [.025,.975]).tolist(),
                    improved=int(np.sum(means>1.e-8)), worse=int(np.sum(means< -1.e-8)),
                    by_mechanism=dict(zip(NEW, diff.reshape(-1, 4).mean(0).tolist(), strict=True)))
    q = 1. if threshold is not None else 0.
    triple = [float(abs(q-x.mean())) for x in (original, alternative, fixed)]
    return dict(own_exchange_fixed=triple, own_advantage=comparison(d), own_over_fixed=comparison(fixed-original),
                exchange_over_fixed=comparison(fixed-alternative), excluding_self=float(d.mean()*n/(n-1)))


def main(root, data, out):
    y, z, spec, count = assemble(root, data)
    result = dict(spec=spec, executions=count, groups=len(y), diagnostic_combinations=GROUP,
                  comparisons={str(t): summarize(y, z, t) for t in (None, 2, 5, 10)})
    out.mkdir(exist_ok=True, parents=True)
    (out/"summary.json").write_text(json.dumps(result, indent=1, allow_nan=False)+"\n")
    for t, v in result["comparisons"].items():
        print(t, v["own_exchange_fixed"], v["own_advantage"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "data", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    main(a.root, a.data, a.out)
