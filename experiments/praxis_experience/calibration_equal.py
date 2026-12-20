"""Compare moving and settled readings at fixed sample count and noise draws.

The arm executes the same commands in each comparison. Only the times at
which the estimator observes the hand change. Hold the fitted temporal model,
belief update, sensor noise realizations and scoring trajectories fixed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from calibration_belief import prior, update
from calibration_forecast import capture
from calibration_map import FAMILIES
from calibration_stream import response
from loop_plan import sha, MEMORY_SHA
from native_readout import uncertainty
from tempo_memory import fit

NAMES = ("single", "anchor_fixed", "pair_fixed")
SCHEDULES = {"motion": tuple(range(18)), "hold": tuple(range(18, 36)),
             "spread": tuple(range(1, 36, 2))}
STD = .7


def prepare_inputs(root):
    path = root/"cal-plan/memory-11.npz"
    if sha(path) != MEMORY_SHA:
        raise ValueError("Unexpected calibration plan")
    with np.load(path, allow_pickle=False) as z:
        names = list(z["methods"])
        ids = [names.index(x) for x in NAMES]
        return dict(settings=z["settings"], targets=z["targets"], probes=z["probes"][:, :, ids],
                    sources=z["sources"], beta=z["beta"][:, :, [names.index(n) for n in ("raw", "constant", "oracle")]])


def replay(root, data, i, model):
    seed = data["settings"][i]
    path = root/"cal-test"/f"probe-{seed}.npz"
    assert sha(path) == data["sources"][i]
    with np.load(path, allow_pickle=False) as p:
        key = str(p["task"])+"-"+str(int(p["scene"]))
        with np.load(root/"tapes"/(key+".npz"), allow_pickle=False) as t:
            start = t["hand"][0, :3].astype(float)
        sample = p["hand"].astype(float)
        candidates = [response(model, start, u[:, :12]) for u in p["motion"]]
    common = np.random.default_rng([5991, int(seed)]).normal(0., STD, size=(2, 18, 2))
    rows = []
    for g in range(len(FAMILIES)):
        cases = []
        for actions in data["probes"][i, g]:
            for times in SCHEDULES.values():
                b = prior()
                for j, k in enumerate(actions):
                    if k < 0:
                        break
                    base, design = candidates[k]
                    z = sample[g, k, :, :2]*1000.-base
                    for tick, eps in zip(times, common[j], strict=True):
                        b = update(b, design[tick], z[tick]+eps, STD)
                cases.append(b.estimate())
        rows.append(cases)
    return np.array(rows)


def evaluate(root, out):
    data = prepare_inputs(root)
    model = fit(root)
    by_case = np.stack([replay(root, data, i, model) for i in range(len(data["settings"]))])
    data["methods"] = ("raw", "constant", "oracle") + tuple(a+"_"+s for a in NAMES for s in SCHEDULES)
    data["beta"] = np.concatenate([data["beta"], by_case], axis=2)
    forecasts, ids, tasks, scenes = capture(root, data)
    summary = {}
    groups = np.unique(ids)
    for tag, families in (("usual", [1, 2, 3, 4]), *((n, [i]) for i, n in enumerate(FAMILIES))):
        scores = np.stack([forecasts[ids == i][:, families].mean((0, 1)) for i in groups])
        stats = {}
        for k, name in enumerate(NAMES):
            values = scores[:, 3+3*k:6+3*k, 0]
            r = dict(zip(SCHEDULES, values.mean(0).tolist(), strict=True))
            for j in (0, 2):
                r["gain_"+list(SCHEDULES)[j]] = uncertainty(groups, values[:, 1]-values[:, j])
            stats[name] = r
        summary[tag] = stats
    out.mkdir(exist_ok=False)
    record = dict(summary=summary, samples=SCHEDULES, code=sha(__file__), noise=STD)
    (out/"summary.json").write_text(json.dumps(record, indent=2, allow_nan=False)+"\n")
    np.savez_compressed(out/"paired.npz", errors=forecasts, index=ids, task=tasks, scene=scenes,
                        methods=data["methods"], beta=data["beta"], settings=data["settings"])
    print(summary["usual"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    evaluate(args.root, args.out)
