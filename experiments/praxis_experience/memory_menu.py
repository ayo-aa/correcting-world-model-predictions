"""Evaluate whether a special match between goal and candidate size drives regret.

Every controller receives identical movements and goals. The off-axis goals
use 96 directions drawn on a sphere and their opposites. The distance draws
are independent of the robot observations and of the available adjustments.
Each decision has one weight regardless of how many goals it receives.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from contact_score import NAMES, summaries
from memory_decisions import DIR, distribute, regret
from surface_analysis import sha

SEED = 871248
SUBSETS = dict(original=np.arange(8), full=np.arange(26), skip6=np.r_[0:8, 14:26])
PAIRS = (("command", "forecast"), ("imagined", "forecast"), ("command", "current"),
         ("command", "finger"), ("command", "mean_gain"), ("command", "risk"),
         ("mean_gain", "risk"), ("command", "median"), ("command", "matrix"),
         ("command", "clip"))
COUNT = 96


def goals():
    rng = np.random.default_rng(SEED)
    d = rng.normal(size=(COUNT, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    r = rng.uniform(3., 21., size=(COUNT, 1))
    axes = DIR[np.arange(COUNT) % 6]
    both = lambda x: np.concatenate([x, -x], axis=0)
    return dict(axes6=6.*DIR, sphere6=both(6.*d), sphere=both(r*d), axes=both(r*axes))


def costs(z, target):
    y = np.asarray(z, float)
    x = np.asarray(target, float)
    sq = np.sum(y*y, axis=-1)[:, None, :]+np.sum(x*x, axis=1)[None, :, None]
    d = sq-2.*np.einsum("naf,gf->nga", y, x)
    if np.min(d) < -.00001:
        raise ValueError("Invalid distance")
    # Round below the sensor resolution to treat analytic ties symmetrically.
    return np.sqrt(np.maximum(d, 0.)).round(9)


def unit(selection, matrix, bank, contact, indices, target):
    y = contact["position"][selection, :len(NAMES)]
    true = (y[:, 1:]-y[:, :1])*1000.
    u = contact["choices"][selection, 1:9]
    steps = np.concatenate([u, .5*u[:, :6], 1.5*u[:, :6], 2.*u[:, :6]], axis=1)
    step = steps[:, indices]
    true_cost = costs(true[:, indices], target)
    baseline = costs(step, target)
    x = matrix["matrix"][selection]
    gain = np.trace(x, axis1=-2, axis2=-1)/3.
    clipped = gain.clip(0., 1.)
    proposals = dict(command=baseline)
    for lab, source in [("forecast", "forecast"), ("current", "current"),
                        ("imagined", "imagined_only"), ("finger", "finger_end")]:
        s = bank[source][selection]
        proposals[lab] = costs(step*s[:, None, None], target)
    proposals["mean_gain"] = costs(step*clipped.mean(1)[:, None, None], target)
    proposals["clip"] = costs(step*gain.mean(1).clip(0., 1.)[:, None, None], target)
    per = np.einsum("nai,nkij->nkaj", step, x)
    proposals["matrix"] = costs(per.mean(1), target)
    proposals["median"] = costs(np.median(per, axis=1), target)
    risk = np.zeros_like(baseline)
    for v in clipped.T:
        risk += costs(step*v[:, None, None], target)/len(clipped.T)
    proposals["risk"] = risk.round(8)
    out = {}
    for k, v in proposals.items():
        weights = distribute(v, baseline)
        r = regret(true_cost, weights)
        out[k] = r.mean(1)
        out[k+"_size"] = (weights*np.linalg.norm(step, axis=-1)[:, None, :]).sum(-1).mean(1)
    for a, b in PAIRS:
        out[a+"-"+b] = out[a]-out[b]
    return out


def gather(root, split):
    def load(folder, stem):
        with np.load(root/folder/(stem+".npz"), allow_pickle=False) as f:
            return {k: f[k] for k in f.files}
    bank = load("retrieval-controls", "point-"+split)
    matrix = load("retrieval-matrix", split+"-current")
    contact = load("contact-analysis", split)
    for src in (matrix, contact):
        for k in ("rows", "task", "call", "scene"):
            np.testing.assert_array_equal(src[k], bank[k])
    return bank, matrix, contact

def run(root, out):
    spec = dict(aim="Check the interaction of action spacing, target angle and correction.",
                purpose="Exploratory analysis after the extended 6 mm candidate comparison.",
                seed=SEED, draws=COUNT, count=len(NAMES)-1,
                goals="3 to 21 mm uniformly along random unit vectors paired with their opposites.",
                primary="Command versus forecast under off-axis variable distances with all 26 actions.",
                comparison="Also remove the six 6 mm moves, hold goal size fixed, or use the axes.",
                uncertainty="Pair scenes across tasks and weight each episode equally.",
                sources={k: sha(Path(__file__).with_name(k)) for k in
                         ("memory_menu.py", "contact_score.py", "memory_decisions.py", "action_memory.py")})
    out.mkdir(exist_ok=True, parents=True)
    plan = out/"protocol.json"
    s = json.dumps(spec, indent=2)+"\n"
    if plan.exists() and plan.read_text() != s:
        raise ValueError("Menu plan changed")
    plan.write_text(s)
    for split in ("eval", "pilot", "rotation"):
        bank, m, c = gather(root, split)
        ids = np.arange(len(bank["rows"]))
        combined = {}
        for name, ix in SUBSETS.items():
            combined[name] = {}
            for key, target in goals().items():
                chunks = [unit(j, m, bank, c, ix, target) for j in np.array_split(ids, 1+len(ids)//24)]
                all_data = {k: np.concatenate([row[k] for row in chunks]) for k in chunks[0]}
                q = summaries(bank, np.ones(len(ids), bool), all_data)
                combined[name][key] = q
                if name == "full" and key == "sphere":
                    np.savez_compressed(out/(split+".npz"), **all_data, goals=target, rows=bank["rows"])
                    print(split, name, key, q["command-forecast"], flush=True)
        (out/(split+".json")).write_text(json.dumps(combined, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.root, args.out)
