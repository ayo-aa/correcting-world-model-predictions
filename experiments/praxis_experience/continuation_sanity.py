"""Challenge whether local action-effect estimates help a direct controller.

Use the original goals and a second target set whose displacements are
independent of the proposed arm movement. Run these checks on frozen
predictions. The independent targets and release model are exploratory.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from continuation_data import check, visible, sha
from continuation_learning import rules
from continuation_score import protocol, goal_average, measure, METRICS
from response_data import subset, DIRECTIONS
from response_memory import objectives, distances_to_goal
from response_score import describe


def plan(root):
    p = root/"checks.json"
    obj = dict(suite=protocol(root), code=sha(__file__), inputs="Same 24 available actions.",
               direct="Choose nearest requested endpoint. Always close on carrying goals.",
               keep="For the keep goal, close when height exceeds 60 mm and closure is between .1 and .9.",
               distance="Use actual distance in mm minus the best attainable value for each stance.",
               alternate="For the secondary check use 30 mm along six signed axes, plus staying still.",
               fall="Model a fall on full release from a likely grasp. Use an approximate resting height of 30 mm.",
               scope="Secondary checks on the primary scores. Contact signals appear only after prediction.")
    text = json.dumps(obj, sort_keys=True, indent=2)+"\n"
    if not p.exists():
        p.write_text(text)
    if p.read_text() != text:
        raise ValueError("Changed stress test")
    return sha(p)


def targets(p):
    goal = objectives(p)
    fixed = goal.copy()
    fixed[:, 1:] = 30.*DIRECTIONS
    return {"original": goal, "independent": fixed}


def direct(p, goals):
    r = p["request"][:, 1:7, -1]
    nearest = np.linalg.norm(r[:, None]-goals[:, :, None], axis=-1).argmin(-1)
    h, g = p["pinch"][:, -1, 2], p["hand"][:, -1, 7]
    likely = (h > .060) & (g > .1) & (g < .90)
    choice = nearest+18
    rule = choice.copy()
    rule[:, 0] = nearest[:, 0]+np.where(likely, 18, 12)
    release = choice.copy()
    release[:, 0] = nearest[:, 0]+12
    return {"direct": rule, "closed": choice, "release": release}


def fall(p):
    """Approximate a freely released object's new altitude above a table."""
    pred = rules(p)["gated"].copy()
    g, h = p["hand"][:, -1, 7], p["pinch"][:, -1, 2]*1000.
    likely = (h > 60.) & (g > .1) & (g < .63)
    released = np.max(p["finger"], axis=-1) <= .1
    pred[..., 2] = np.where(likely[:, None] & released, 30.-h[:, None], pred[..., 2])
    return pred


def evaluate(q, models, goal):
    p = visible(q)
    cost = distances_to_goal(q["displacement"][:, None, 1:], goal)[:, 0]
    scores = {}
    for key, choice in direct(p, goal).items():
        values = np.take_along_axis(cost, choice[..., None], axis=-1)[..., 0]-cost.min(-1)
        scores[key] = dict(keep=values[:, 0], carry=values[:, 1:].mean(-1), decision=goal_average(values))
    for name, estimates in {**models, "fall": fall(p)[None]}.items():
        stats = []
        for v in estimates:
            pref = distances_to_goal(v[:, None], goal)[:, 0]
            s, _ = measure(q["displacement"], v, pref, goal, q["flags"][:, :, 0])
            stats.append(s)
        m = np.mean(stats, axis=0)
        scores[name] = {k: m[:, i] for i, k in enumerate(METRICS)}
    return scores


def examine(root, phase):
    print(plan(root))
    if phase == "plan":
        return
    held = phase == "held"
    with np.load(root/("cross.npz" if held else "archive.npz"), allow_pickle=False) as f:
        all_rows = dict(f)
    check(all_rows, not held)
    q = subset(all_rows, all_rows["split"] == ("held" if held else "eval"))
    with np.load(root/phase/"decisions.npz", allow_pickle=False) as raw:
        for k in ("task", "scene", "cell", "call", "body"):
            np.testing.assert_array_equal(q[k], raw[k])
        models = {k: raw["pred_"+k] for k in ("gated", "native-history", "one-history", "panel-history",
                                                "panel-error", "panel-now", "panel-recent")}
        expected = {k: raw["scores_"+k].mean(0) for k in models}
    dest = root/("checks-"+phase)
    dest.mkdir(exist_ok=True)
    result = {}
    raw = {}
    for family, goal in targets(visible(q)).items():
        scores = evaluate(q, models, goal)
        if family == "original":
            for k, ref in expected.items():
                np.testing.assert_allclose(np.column_stack(list(scores[k].values())), ref, atol=1.e-8)
        for metric in ("keep", "carry", "decision", "improvement", "effect", "failure"):
            lines = {k: z[metric] for k, z in scores.items() if metric in z}
            key = family+"-"+metric
            raw.update({key+"-"+k: x for k, x in lines.items()})
            for name in ("direct", "gated", "fall", "panel-history"):
                for k in ("one-history", "panel-history", "panel-error"):
                    if name in lines and name != k:
                        lines[name+"__minus__"+k] = lines[name]-lines[k]
            result[key] = describe(q, lines)
    np.savez_compressed(dest/"checks.npz", **raw)
    (dest/"statistics.json").write_text(json.dumps(result, indent=1, allow_nan=False)+"\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("phase", choices=("plan", "source", "held"))
    args = ap.parse_args()
    examine(args.root, args.phase)
