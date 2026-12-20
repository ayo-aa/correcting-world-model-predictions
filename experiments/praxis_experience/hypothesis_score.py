"""Test whether predicting a mixture transfers between tasks and command ranges.

Train once per model and evaluate the same weights on both ranges. The
larger changes reproduce training interventions on separate scenes. Smaller
changes include finger timing and offsets outside the training menu.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from continuation_learning import rows_for, TREES
from continuation_sanity import targets
from continuation_score import measure
import gentle_data
import gentle_score as small
import motion_evaluation as evaluation
import motion_hypotheses as mix
import motion_learner as model
from recorded_motion import preparation
from response_data import subset
from response_memory import distances_to_goal

SEEDS = evaluation.SEEDS
CODE = ("hypothesis_score.py", "motion_hypotheses.py")
COMPARISONS = (
    ("fall", "windows"), ("early-camera", "windows"), ("early-gain", "windows"),
    ("early-camera", "windows-geometry"), ("windows", "windows-risk"),
    ("fall", "ordinary"), ("native", "ordinary"), ("ordinary", "change"),
    ("fall", "change"), ("one", "change"), ("one-gain", "change"), ("change", "change-risk"),
    ("fall", "change-risk"), ("change", "change-near"), ("change", "change-geometry"),
    ("one", "change-geometry"), ("change-geometry", "change-video"),
    ("change-geometry-risk", "change-video-risk"), ("change-near", "change-near-risk"),
    ("windows", "windows-geometry"), ("ordinary", "ordinary-risk"),
)
CONTROL = ("fall", "early-camera", "early-gain", "native", "one", "one-gain")


def freeze(root):
    batch = root/"feedback/hypotheses"
    batch.mkdir(exist_ok=True)
    payload = dict(analysis=small.protocol(root), code={k: small.sha(Path(__file__).with_name(k)) for k in CODE},
                   meaning="Compare an unbounded learned offset with a weighted set of possible outcomes.",
                   choices=mix.OPTIONS, scale=mix.MEASUREMENT_MM, targets="Use the closest alternative when it saves over 5 mm.",
                   weights="Estimate the distribution with 96 randomized trees. Train separately for each experience source.",
                   prices="Compare distance to the weighted mean and weighted distances to possible endpoints.",
                   main="In both transfer directions compare ordinary camera training to a 3D offset trained on identical rows.",
                   control="The same camera geometry and training method isolate the form of the learned correction.",
                   extra="Compare training on original actions and single changes with the exact replay measurements.",
                   held="Use the 16 independent tasks to check both action ranges.",
                   limits="The source and transfer tests inform development. The rule family comes from these tasks.",
                   seeds=SEEDS, comparisons=COMPARISONS)
    text = json.dumps(payload, indent=2, sort_keys=True)+"\n"
    path = batch/"plan.json"
    if not path.exists():
        path.write_text(text)
    if path.read_text() != text:
        raise ValueError("Changed hypothesis test")
    return small.sha(path)


def assess(p, y, goals, prices=None):
    if y.shape[1] == len(small.GRID):
        return small.assess(p, y, goals, prices)
    values = []
    for key, g in goals.items():
        pref = distances_to_goal(y[:, None], g)[:, 0] if prices is None else prices[key]
        u, _ = measure(p["displacement"], y, pref, g, p["flags"][:, :, 0])
        values.append(u)
    return np.column_stack((values[0], values[1][:, [4, 5, 6, 12]]))


def train_models(p, b, seeds=SEEDS, trees=TREES):
    x, _, y, ok = evaluation.early_inputs(p, "spatial")
    windows = mix.prepare(x)
    cases = mix.prepare(evaluation.visible(b, "spatial"))
    for seed in seeds:
        rows = np.flatnonzero(ok)
        before = windows.take(rows, np.zeros(len(rows), int))
        weight = model.weights(p["task"], p["scene"], rows)
        for view, suffix in (("relative", ""), ("geometry", "-geometry")):
            yield "windows"+suffix, seed, view, mix.fit(before, y[rows], weight, seed, view, trees=trees)
        for k in ("native", "one"):
            rows, actions = rows_for(len(b["task"]), k, seed)
            sample = cases.take(rows, actions)
            label = b["displacement"][rows, actions]
            weight = model.weights(b["task"], b["scene"], rows)
            if k == "native":
                yield "ordinary", seed, "relative", mix.fit(sample, label, weight, seed, trees=trees)
                continue
            for name, view, strategy in [("change", "relative", "anchored"),
                                         ("change-near", "relative", "near"),
                                         ("change-geometry", "geometry", "anchored"),
                                         ("change-video", "video", "anchored")]:
                yield name, seed, view, mix.fit(sample, label, weight, seed, view, strategy, trees)


def controls(root, phase, q, menu):
    folder = root/"feedback"/("small" if menu == "small" else "")/phase
    with np.load(folder/"estimates.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(f["seeds"], SEEDS)
        for k in ("task", "scene", "call", "cell", "body"):
            np.testing.assert_array_equal(f[k], q[k])
        return {k: f["score_"+k] for k in CONTROL}


def run(root, phase, p, b, tests, spec):
    assert set(b["split"]) == set(p["split"]) == {"train"}
    assert all(set(b["scene"]).isdisjoint(q["scene"]) for q in tests.values())
    menus = {k: mix.prepare(evaluation.visible(q, "spatial")) for k, q in tests.items()}
    goals = {k: targets(preparation(q)) for k, q in tests.items()}
    entries = {k: {} for k in tests}
    values = {k: {} for k in tests}
    for name, seed, view, net in train_models(p, b):
        for k, q in tests.items():
            menu = menus[k]
            w = mix.estimates(net, menu, view)
            y = mix.expected(menu.endpoints, w)
            prices = {g: mix.price(menu.endpoints, w, v) for g, v in goals[k].items()}
            normal = assess(q, y, goals[k])
            risk = assess(q, y, goals[k], prices)
            entries[k].setdefault(name, []).append(normal)
            entries[k].setdefault(name+"-risk", []).append(risk)
            values[k].setdefault(name, []).append(w)
        if seed == SEEDS[-1]:
            print(phase, name, flush=True)
    for k, q in tests.items():
        out = root/"feedback/hypotheses"/k/phase
        out.mkdir(parents=True, exist_ok=True)
        scores = {j: np.stack(z) for j, z in entries[k].items()}
        control = controls(root, phase, q, k)
        baseline = assess(q, menus[k].endpoints[:, :, 0], goals[k])
        np.testing.assert_allclose(control["fall"][0], baseline)
        scores.update(control)
        labels = small.NAMES if k == "small" else evaluation.LABELS
        columns = ("arm", "grip", "effect", "original", "decision", "keep", "carry")
        columns += ("timing", "other_decision", "worse", "better") if k == "small" else ("other_choice",)
        stats = evaluation.summarize(q, scores, COMPARISONS, labels, columns)
        np.savez_compressed(out/"estimates.npz", spec=spec, seeds=SEEDS, metrics=labels,
                            endpoints=menus[k].endpoints, names=mix.OPTIONS,
                            **{j: q[j] for j in ("task", "scene", "call", "cell", "body")},
                            **{"score_"+j: v for j, v in scores.items()},
                            **{"weight_"+j: np.stack(v) for j, v in values[k].items()})
        (out/"statistics.json").write_text(json.dumps(stats, indent=1, allow_nan=False)+"\n")
        print(k, [(s, round(stats["effect"][s]["mean"], 3)) for s in ("fall", "windows", "ordinary", "change")])


def main(root, phase):
    spec = freeze(root)
    print("Protocol", spec, flush=True)
    if phase == "plan":
        return
    p, b, q = evaluation.data(root, phase)
    small_test = gentle_data.dataset(root, "source" if phase == "transfer" else phase, q)
    tests = dict(large=q, small=small_test)
    if phase == "transfer":
        for task in evaluation.ORIGINS:
            run(root, phase+"/"+task, subset(p, p["task"] != task), subset(b, b["task"] != task),
                {k: subset(t, t["task"] == task) for k, t in tests.items()}, spec)
    else:
        run(root, phase, p, b, tests, spec)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("phase", choices=("plan", "source", "pilot", "transfer", "held"))
    a = ap.parse_args()
    main(a.root, a.phase)
