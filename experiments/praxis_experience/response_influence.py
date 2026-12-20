"""Diagnose a simulator failure without changing any decision.

The main table keeps every endpoint. Additional views stop the failed
trajectory when the simulator first flags the loss, cap extra distance
uniformly, or remove the affected scene identifier from both tasks. The
last view is an influence check only. All reported distances use mm.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from response_data import Q, archive_trials, sha, stack, subset
from response_memory import objectives, distances_to_goal, hand_position
from response_score import stable_mix, MEASURES, weighted, describe
from response_trace import NAME, CALL


def chosen(saved, p):
    n = len(p["task"])
    ix = np.arange(n)
    out = {}
    for name in ("forecast-grip", "proprio-grip", "images-grip", "forecast-marker", "proprio-marker"):
        key = name+"-choices"
        fixed = 2 if "marker" in name else 3
        for label, j in (("prior", 0), ("one", 1), ("active", saved[name+"-active-probe"]+1),
                         ("fixed", 1+fixed)):
            out[name+"-"+label] = saved[key][ix, j]
    goal = objectives(p)
    controls = p["request"][:, Q:Q+6, -1]
    choice = np.linalg.norm(controls[:, None]-goal[:, :, None], axis=-1).argmin(2)
    height = np.array([hand_position(a)[2] for a in p["palm"]])
    grip = p["palm"][:, 7]
    explicit = choice+18
    keep = (height > .060) & (grip > .10) & (grip < .90)
    explicit[:, 0] -= np.where(keep, 0, 6)
    out.update(direct=explicit, hand=choice)
    return out


def goalloss(y, g, choices, flag):
    loss = distances_to_goal(y[:, None], g)[:, 0]
    best = loss.min(-1)
    # Weight the six requested placements jointly and the stationary goal equally.
    w = np.array([.5]+[1./12.]*6)
    result = {}
    for k, act in choices.items():
        paid = np.take_along_axis(loss, act[..., None], -1)[..., 0]
        z = paid-best
        assert z.min() >= -1.e-9 and np.isfinite(z).all()
        hits = np.take_along_axis(flag, act, -1)
        result[k] = dict(raw=(w*z).sum(-1), failed=(hits*w).sum(-1), picks=hits.sum(-1),
                         acceptable=((z <= 5.)*w).sum(-1), tail=((z > 50.)*w).sum(-1),
                         **{f"cap_{i}": (np.minimum(z, i)*w).sum(-1) for i in (20, 50, 100, 200)})
    return result


def diagnostic(p, saved, trace):
    for k in ("task", "scene", "call", "cell"):
        np.testing.assert_array_equal(p[k], saved[k])
    records = chosen(saved, p)
    y = p["displacement"][:, Q:, -1].copy()
    goals = objectives(p)
    flag = p["any_failure"][:, Q:, 0]
    i, j = np.where(flag)
    assert len(i) == 1
    i, j = int(i[0]), int(j[0])
    assert p["task"][i] == "peg_in_hole_6mm" and p["scene"][i] == 2200 and p["call"][i] == CALL
    assert j == 23
    curve = trace["traces"][3]
    k = int(np.flatnonzero(curve[:, 8])[0])
    point = (curve[k, :3]-trace["start"])*1000.
    np.testing.assert_allclose(y[i, j], (curve[-1, :3]-trace["start"])*1000., atol=1.e-4)
    stop = y.copy()
    stop[i, j] = point
    a = goalloss(y, goals, records, flag)
    b = goalloss(stop, goals, records, flag)
    weights = stable_mix(p["task"], p["scene"], len(y))
    keep = p["scene"] != 2200
    sub = stable_mix(p["task"][keep], p["scene"][keep], int(keep.sum()))
    summary = {}
    for name, vals in a.items():
        oracle = saved["rule_direct"][:, 2] if name == "direct" else saved["score_"+name][:, MEASURES.index("decision")]
        np.testing.assert_allclose(vals["raw"], oracle, rtol=0., atol=1.e-7)
        vals["stop"] = b[name]["raw"]
        result = {k: float(weighted(v, weights)) for k, v in vals.items()}
        result.update(failed_picks=int(vals["picks"].sum()), decisions=int(len(vals["raw"])),
                      influence=float(weights[i]*vals["raw"][i]), other_seeds=float(weighted(vals["raw"][keep], sub)),
                      median=float(np.median(vals["raw"])), choices_on_failure=records[name][i].tolist())
        summary[name] = result
    diff = {}
    main = "forecast-grip-active"
    for baseline in ("forecast-grip-prior", "forecast-grip-one", "forecast-grip-fixed", "images-grip-active",
                     "proprio-grip-active", "forecast-marker-active", "direct"):
        for measure in ("raw", "stop", "cap_20", "cap_50", "cap_100", "cap_200"):
            diff[baseline+"-"+measure] = a[baseline][measure]-a[main][measure]
    return dict(primary=main, fail_step=k+1, stop_distance=float(np.linalg.norm(point)),
                final_distance=float(np.linalg.norm(y[i, j])), weight=float(weights[i]),
                methods=summary, comparisons=describe(p, diff),
                grid=dict(trials=int(np.prod(trace["grid"].shape[:2])), losses=int(trace["grid"][:, :, -1, 8].sum())))


def run(root, out):
    panel = stack(archive_trials(root))
    p = subset(panel, panel["split"] == "eval")
    with np.load(root/"response-locked/source/scores.npz") as h, np.load(root/"trace"/NAME) as t:
        assert str(t["reference"]) == sha(root/"contacts"/NAME)
        assert str(t["source"]) == sha(root/"tapes"/NAME)
        assert str(t["code"]) == sha(Path(__file__).with_name("response_trace.py"))
        result = diagnostic(p, dict(h), dict(t))
    out.mkdir(exist_ok=True, parents=True)
    (out/"influence.json").write_text(json.dumps(result, indent=1, allow_nan=False)+"\n")
    print("Terminal step", result["fail_step"], "raw", result["final_distance"], "stopped", result["stop_distance"])
    for k in ("direct", "forecast-grip-prior", "forecast-grip-one", "forecast-grip-fixed",
              "forecast-grip-active", "images-grip-active", "forecast-marker-active", "proprio-marker-active"):
        x = result["methods"][k]
        print(k, *(round(x[j], 3) for j in ("raw", "stop", "cap_50", "other_seeds", "influence",
                                             "acceptable", "failed_picks")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    run(args.root, args.out)
