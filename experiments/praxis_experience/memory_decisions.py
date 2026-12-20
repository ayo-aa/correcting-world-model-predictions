"""Test whether the recorded memory predictions change an actual decision.

Each comparison uses eight unexecuted branches restored to one H100 state.
The reference is the effect of the original proposal at the same instant.
Only the scorer sees realized 3D positions. All controllers know the requested
change in mm and the candidate poses. Predictions for every method are fixed
before any measured action effect is used to evaluate a decision.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from arm_branches import BASE, PROBES, QUERY
from arm_coupling import tool
from arm_data import prepare
from native_readout import uncertainty
from surface_analysis import sha

DIR = np.repeat(np.eye(3), 2, axis=0)*np.tile([[1.], [-1.]], (3, 1))
TARGETS = (6., 3., 9., 12.)
MODELS = ("nominal", "half", "finger_end", "direct_video", "current", "forecast",
          "imagined_only", "wrong_experience", "taps")
PAIRS = (("imagined_only", "forecast"), ("current", "forecast"), ("current", "taps"),
         ("nominal", "forecast"), ("half", "forecast"), ("finger_end", "forecast"),
         ("direct_video", "forecast"), ("wrong_experience", "forecast"))
COSTS = ("direction",)+tuple("shift_%d" % v for v in TARGETS)


def loss(pred, objective):
    """Smaller values are better. Shape is (decision, goal, action)."""
    if objective == "direction":
        return -np.einsum("gd,nad->nga", DIR, pred)
    if objective not in COSTS:
        raise KeyError(objective)
    goal = DIR*float(objective.split("_")[1])
    return np.linalg.norm(pred[:, None]-goal[None, :, None], axis=-1)


def distribute(cost, fallback=None):
    winners = cost == cost.min(axis=-1, keepdims=True)
    if fallback is not None:
        winners &= np.where(winners, fallback, np.inf).min(axis=-1, keepdims=True) == fallback
    counts = winners.sum(-1, keepdims=True)
    assert np.all(counts > 0)
    return winners/counts


def regret(cost, w):
    delta = cost-cost.min(axis=-1, keepdims=True)
    return np.sum(delta*w, axis=-1)


def effects(t, bank):
    i, o = bank["rows"], bank["obj"]
    assert np.all(t.mask[i, o])
    np.testing.assert_array_equal(t.p.task[i], bank["task"])
    np.testing.assert_array_equal(t.p.seed[i], bank["scene"])
    u = tool(t.arm[i, :, 11])
    changes = 1.e3*(u[:, len(PROBES):]-u[:, :1])
    values = {k: (np.ones(len(i)) if k == "nominal" else np.full(len(i), .5)
                     if k == "half" else bank[k].astype(float)) for k in MODELS}
    assert all(((z >= 0) & (z <= 1)).all() for z in values.values())
    np.testing.assert_allclose(bank["scale"], changes[:, ::2]-changes[:, 1::2], atol=1.e-9)
    models = {k: v[:, None, None]*changes for k, v in values.items()}
    realized = t.y[i, BASE, :, o]-t.trial.support[i, BASE, 0, o][:, None]
    np.testing.assert_allclose(bank["effect"], realized[:, ::2]-realized[:, 1::2], atol=1.e-9)
    return models, values, realized


def best_shared(scale, truth):
    """Fit a separate number at every trial using the answers, only as a bound.

    The average of vector lengths is convex in the shared multiplier. Ternary
    search also handles flat minima and endpoints at exactly zero or one.
    """
    def z(x):
        return np.linalg.norm(scale*x[:, None, None]-truth, axis=-1).mean(-1)
    a = np.zeros(len(truth))
    b = np.ones(len(truth))
    candidates = [a, b]
    for _ in range(70):
        low, high = (2*a+b)/3., (a+2*b)/3.
        left = z(low) < z(high)
        a, b = np.where(left, a, low), np.where(left, high, b)
    candidates.append(.5*(a+b))
    return np.min(np.stack([z(c) for c in candidates]), axis=0)


def summarize(bank, raw):
    group = bank["group"]
    ids = np.unique(group)
    trial = [np.flatnonzero(group == i) for i in ids]
    task, seed = [np.array([bank[key][x[0]] for x in trial]) for key in ("task", "scene")]
    means = {k: np.array([v[ix].mean() for ix in trial]) for k, v in raw.items()}
    summary = {}
    for key in ("all", *np.unique(task)):
        keep = np.ones_like(seed, bool) if key == "all" else task == key
        value = {k: float(z[keep].mean()) for k, z in means.items()}
        gains = {a+"-"+b: uncertainty(seed[keep], means[a][keep]-means[b][keep]) for a, b in PAIRS}
        summary[str(key)] = dict(means=value, gains=gains)
    return summary

def evaluate(table, bank):
    pred, values, y = effects(table, bank)
    saved = {k: bank[k] for k in ("rows", "scene", "task", "call", "group", "obj")}
    out = dict(calls=len(y), zeros={k: int((v == 0.).sum()) for k, v in values.items()})
    target = y[:, ::2]-y[:, 1::2]
    gap = {k: np.linalg.norm(u[:, ::2]-u[:, 1::2]-target, axis=-1) for k, u in pred.items()}
    floor = best_shared(bank["scale"], target)
    for k in MODELS[2:]:
        np.testing.assert_allclose(gap[k], bank["error_"+k], atol=1.e-9)
        assert np.all(gap[k].mean(1) >= floor-1.e-7)
    out["estimate"] = summarize(bank, {**gap, "lower_bound": floor})
    saved.update(target=y, proposals=pred["nominal"], floor=floor)
    for goal in COSTS:
        ranks = {k: loss(u, goal) for k, u in pred.items()}
        true = loss(y, goal)
        for ties in ("commands", "uniform"):
            weights = {k: distribute(c, ranks["nominal"] if ties == "commands" else None)
                       for k, c in ranks.items()}
            if goal == "direction" and ties == "commands":
                for v in weights.values():
                    np.testing.assert_array_equal(v, weights["nominal"])
            raw = {k: regret(true, w) for k, w in weights.items()}
            raw["random"] = regret(true, np.full_like(true, 1./len(QUERY)))
            label = goal+"_"+ties
            for k in MODELS:
                if ties == "commands":
                    saved["choice_"+label+"_"+k] = weights[k]
                    saved["regret_"+label+"_"+k] = raw[k]
            summary = summarize(bank, raw)
            changes = {}
            for a, b in PAIRS:
                change = np.any(weights[a] != weights[b], axis=-1)
                positive = (values[a] > 0.) & (values[b] > 0.)
                delta = raw[a]-raw[b]
                changes[a+"-"+b] = dict(diff=int(change.sum()), n=int(change.size),
                    benefit=int((delta > 1.e-6).sum()), harm=int((delta < -1.e-6).sum()),
                    positive_diff=int(change[positive].sum()), positive_n=int(change[positive].size))
            summary["changes"] = changes
            out[label] = summary
    return out, saved


def main(root, out, plan_only):
    out.mkdir(exist_ok=True, parents=True)
    spec = dict(methods=MODELS, comparisons=PAIRS, objectives=COSTS, axes=DIR.tolist(),
                reference="The original proposal at tick 12, with no new execution observations.",
                metric="Mean distance lost to the best of eight candidates, in mm. Six balanced directions.",
                control="Maximize reach along each axis. A positive shared multiplier preserves the ranking.",
                main="Match a desired 6 mm shift of the object relative to its original future position.",
                primary="Measured versus imagined values on the same forecast-selected episodes.",
                alternate="Also request 3, 9 or 12 mm. Break ties with raw command utility or uniformly.",
                units="Average goals per decision and decisions per episode. Resample by scene ID.",
                inputs=sha(root/"retrieval-controls"/"protocol.json"), code=sha(Path(__file__)))
    path = out/"protocol.json"
    desc = json.dumps(spec, indent=2)+"\n"
    if path.exists() and path.read_text() != desc:
        raise ValueError("Decision specification changed")
    path.write_text(desc)
    if plan_only:
        return
    t = prepare(root, 12)
    for mode in ("point", "color"):
        for split in ("pilot", "eval", "rotation"):
            src = root/"retrieval-controls"/(mode+"-"+split+".npz")
            with np.load(src, allow_pickle=False) as data:
                bank = {k: data[k] for k in data.files}
            info, saved = evaluate(t, bank)
            info["source"] = sha(src)
            dst = out/src.stem
            dst.with_suffix(".json").write_text(json.dumps(info, indent=2, allow_nan=False)+"\n")
            np.savez_compressed(dst.with_suffix(".npz"), **saved)
            print(mode, split, info["shift_6_commands"]["all"]["gains"]["imagined_only-forecast"],
                  flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--plan", action="store_true")
    a = p.parse_args()
    main(a.root, a.out, a.plan)
