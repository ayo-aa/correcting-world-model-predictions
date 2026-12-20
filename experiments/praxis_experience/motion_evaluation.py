"""Test camera-derived supervision and a physical prior on held decisions.

Inspection of the source episodes informs the design. Keep them exploratory.
The 16 additional tasks remain separate. All methods receive an observation
and an action proposal. Only the evaluator knows the answer at test time.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from continuation_data import sha, check
from continuation_learning import rows_for, TREES
from continuation_sanity import targets, direct
from continuation_score import METRICS, measure, goal_average, protocol
from inquiry_mix import crossed_interval
import motion_baseline as physics
import motion_learner as model
import recorded_motion as natural
from response_data import subset
from response_memory import distances_to_goal
from response_score import grouped, describe
import sensor_pairs as sp

SEEDS = (93841, 12504, 7201, 921, 89067, 32719, 10451, 14211)
ORIGINS = ("peg_in_hole_6mm", "stack_three_blocks")
CODE = ("sensor_geometry.py", "sensor_pairs.py", "recorded_motion.py", "motion_baseline.py",
        "motion_evaluation.py", "motion_learner.py", "inquiry_mix.py", "continuation_sanity.py")
PAIRS = (
    ("gate", "fall"), ("contact", "fall"), ("fall", "early-camera"), ("fall", "early-clean"),
    ("early-camera", "early-video"), ("early-gain", "early-camera"), ("early-point", "early-camera"),
    ("screen-camera", "early-camera"), ("early-camera", "early-clean"),
    ("early-one", "early-camera"), ("early-reference", "early-clean"),
    ("early-clean", "native"), ("native", "one"), ("native-gain", "one-gain"),
    ("fall", "one"), ("fall", "one-gain"), ("early-camera", "one"), ("early-clean", "one"),
    ("native-gain", "native"), ("one-gain", "one"), ("one", "one-video"),
    ("one-noimages", "one-images"), ("one-images", "one-gain"), ("one-screen", "one-gain"),
    ("one-gain", "one-gain-video"), ("early-gain", "early-gain-video"),
    ("early-unmatched", "early-reference"), ("native", "native-video"),
)
LABELS = METRICS+("other_keep", "other_carry", "other_choice", "other_improvement")


def plan(root):
    dest = root/"feedback"
    dest.mkdir(exist_ok=True)
    spec = dict(link=protocol(root/"continued"), code={k: sha(Path(__file__).with_name(k)) for k in CODE},
                order=SEEDS, methods=PAIRS, fields=LABELS, trees=TREES,
                sources="Ordinary 0–12, 3–15 and 6–18 motion in 64 H100 recordings. These windows overlap.",
                source_check="251 previously examined situations from two tasks with separate scene IDs.",
                prospective="384 proposals from 16 tasks outside correction training.",
                geometry="Use matched camera rays to choose an object near the original planned finger path.",
                labels="Camera displacement or the true 3D displacement over the identical eligible windows.",
                intervention="Use one random change at step nine with exact outcomes from simulator replay.",
                priors="No motion, finger commands, a 35 mm contact rule, then release down to 25 mm height.",
                targets="Learn endpoint displacement, a fraction plus offset, or the residual from the release rule.",
                primary="Compare physical rule, ordinary video training and matched simulator interventions.",
                metrics="Action effect error and extra distance for goals given after the forecasts.",
                second="Six 30 mm displacements that are independent of the original intended path.",
                transfer="Also train on the other task alone and measure both source directions.",
                caveat="Only the separate sensor intervention test uses camera labels for changed actions.",
                bootstrap="Resample training runs and source scene IDs or held tasks independently.")
    p = dest/"plan.json"
    text = json.dumps(spec, indent=2, sort_keys=True)+"\n"
    if not p.exists():
        p.write_text(text)
    if p.read_text() != text:
        raise ValueError("Analysis changed")
    return sha(p)


def data(root, phase):
    def load(path):
        with np.load(path, allow_pickle=False) as f:
            return dict(f)
    src = load(root/"continued/archive.npz")
    check(src, True)
    x = load(root/"feedback/recordings.npz")
    natural.verify(x, src)
    images = load(root/"feedback/source-images.npz")
    for k in ("task", "scene", "call", "cell"):
        np.testing.assert_array_equal(src[k], images[k])
    src.update(images)
    train = subset(src, src["split"] == "train")
    early = subset(x, x["split"] == "train")
    if phase == "held":
        p = load(root/"continued/cross.npz")
        check(p, False)
        v = load(root/"feedback/held-images.npz")
        for k in ("task", "scene", "call", "cell"):
            np.testing.assert_array_equal(v[k], p[k])
        p.update(v)
        q = subset(p, p["split"] == "held")
    else:
        q = subset(src, src["split"] == ("pilot" if phase == "pilot" else "eval"))
    if not set(train["scene"]).isdisjoint(set(q["scene"])):
        raise ValueError("Training data overlap")
    return early, train, q


def visible(p, method):
    return sp.visible(natural.preparation(p), p["all_now"], p["all_forecast"], method)[0]


def early_inputs(p, method):
    x, selected, after = sp.labels(p, method)
    y, ok = natural.measured(x["hand"], x["now"], p["end"], after)
    return x, selected, y, ok


def assess(q, proposed, goals):
    rows = []
    for g in goals.values():
        pref = distances_to_goal(proposed[:, None], g)[:, 0]
        cost, decision = measure(q["displacement"], proposed, pref, g, q["flags"][:, :, 0])
        rows.append(cost)
    return np.column_stack((rows[0], rows[1][:, [4, 5, 6, 12]]))


def methods(p, b, q, seeds=SEEDS, trees=TREES, mode="all"):
    frames = {k: visible(q, k) for k in sp.MODES}
    test = {k: model.encode(v) for k, v in frames.items()}
    priors = physics.rule(frames["spatial"])
    for name, y in priors.items():
        yield name, -1, y
    full = mode == "all"
    train = {k: model.encode(visible(b, k)) for k in sp.MODES}
    records = {k: early_inputs(p, k) for k in sp.MODES}
    rgb = {k: model.encode(a[0]) for k, a in records.items()}
    if not np.array_equal(p["step"], np.tile(natural.BEGIN, len(b["scene"]))):
        raise ValueError("Training rows are not contiguous")
    for seed in seeds:
        random_row = 3*np.arange(len(b["scene"]))+np.random.default_rng(seed).integers(3, size=len(b["scene"]))
        def observed(view, indices, kind="residual", feat="geometry", real=False):
            rows = indices
            ids = np.zeros(len(rows), int)
            x = rgb[view].take(rows, ids)
            y = p["truth"][rows] if real else records[view][2][rows]
            w = model.weights(p["task"], p["scene"], rows)
            return model.run(x, test[view], y, w, seed, kind, feat, trees)
        yes = records["spatial"][3]
        ok = np.flatnonzero(yes)
        yield "early-camera", seed, observed("spatial", ok)
        yield "early-clean", seed, observed("spatial", ok, real=True)
        yield "early-video", seed, observed("spatial", ok, feat="video")
        yield "early-gain", seed, observed("spatial", ok, "gain")
        if full:
            yield "early-gain-video", seed, observed("spatial", ok, "gain", "video")
            yield "early-point", seed, observed("spatial", ok, "point")
            yield "early-one", seed, observed("spatial", random_row[yes[random_row]])
            yield "early-reference", seed, observed("spatial", np.arange(len(yes)), real=True)
            yield "early-unmatched", seed, observed("spatial", random_row, real=True)
            yield "screen-camera", seed, observed("screen", np.flatnonzero(records["screen"][3]))
        for strategy in ("native", "one"):
            rows, act = rows_for(len(b["task"]), strategy, seed)
            label = b["displacement"][rows, act]
            w = model.weights(b["task"], b["scene"], rows)
            def current(kind="residual", feat="geometry", view="spatial"):
                x = train[view].take(rows, act)
                return model.run(x, test[view], label, w, seed, kind, feat, trees)
            yield strategy, seed, current()
            yield strategy+"-gain", seed, current("gain")
            yield strategy+"-video", seed, current("residual", "video")
            if strategy == "one" and full:
                yield "one-images", seed, current("gain", "images")
                yield "one-noimages", seed, current("gain", "hand")
                yield "one-screen", seed, current("gain", "geometry", "screen")
                yield "one-gain-video", seed, current("gain", "video")


def summarize(test, entries, pairs=PAIRS, labels=LABELS, columns=None):
    result = {}
    n = max(len(x) for x in entries.values())
    for metric in (columns or labels):
        i = labels.index(metric)
        v = {k: np.broadcast_to(a[:, :, i], (n, len(test["task"]))) for k, a in entries.items()}
        for j, k in pairs:
            if j in v and k in v:
                v[j+"__minus__"+k] = v[j]-v[k]
        stats = describe(test, {k: a.mean(0) for k, a in v.items()})
        matrix = np.stack([grouped(test, a.T)[1].T for a in v.values()], axis=-1)
        for k, interval, runs in zip(v, crossed_interval(matrix), matrix.mean(1).T, strict=True):
            np.testing.assert_allclose(runs.mean(), stats[k]["mean"])
            stats[k].update(combined=interval.tolist(), per_order=runs.tolist())
        result[metric] = stats
    return result


def collect(p, b, q, out, seeds=SEEDS, trees=TREES, mode="all", spec="development"):
    goals = targets(natural.preparation(q))
    out.mkdir(exist_ok=True, parents=True)
    samples, forecasts = {}, {}
    for name, seed, y in methods(p, b, q, seeds, trees, mode):
        if not np.isfinite(y).all():
            raise ValueError("Invalid forecast")
        s = assess(q, y, goals)
        samples.setdefault(name, []).append(s)
        forecasts.setdefault(name, []).append(y)
        if seed == seeds[-1] or seed == -1:
            print(name, s[:, [3, 6, 8]].mean(0).round(3), flush=True)
    names = ("task", "scene", "call", "cell", "body")
    z = {k: q[k] for k in names}
    scores = {k: np.stack(v) for k, v in samples.items()}
    np.savez_compressed(out/"estimates.npz", spec=spec, metrics=LABELS, seeds=seeds, trees=trees,
                        **z, **{"score_"+k: v for k, v in scores.items()},
                        **{"y_"+k: np.stack(v) for k, v in forecasts.items()})
    s = summarize(q, scores)
    (out/"statistics.json").write_text(json.dumps(s, indent=1, allow_nan=False)+"\n")
    return s


def main(root, phase):
    digest = plan(root)
    print("Protocol", digest, flush=True)
    if phase == "plan":
        return
    p, b, q = data(root, phase)
    dest = root/"feedback"/phase
    if phase == "transfer":
        for task in ORIGINS:
            one = subset(p, p["task"] != task)
            two = subset(b, b["task"] != task)
            test = subset(q, q["task"] == task)
            collect(one, two, test, dest/task, mode="transfer", spec=digest)
    else:
        collect(p, b, q, dest, spec=digest)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("phase", choices=("plan", "pilot", "source", "transfer", "held"))
    a = ap.parse_args()
    main(a.root, a.phase)
