"""Score transfer from large changes to previously unseen smaller adjustments.

Rank the original plan alongside all alternatives. Matching the original plan
wins a tie. Evaluate movement effects, opportunity to improve on the original,
and rates of beneficial or harmful changes. The goals remain local and synthetic.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

import gentle_data
from gentle_motion import GRID, sha
from continuation_sanity import targets
from continuation_score import goal_average
import motion_evaluation as evaluation
from recorded_motion import preparation
from response_data import subset
from response_memory import distances_to_goal

CODES = ("gentle_motion.py", "gentle_data.py", "gentle_score.py")
MARGIN = 2.
EPSILON = 1.
MEASURE = ("arm", "grip", "effect", "grip_alone", "timing", "position", "original")
GOALS = ("opportunity", "decision", "gain", "change", "better", "worse", "keep", "carry",
         "cautious", "cautious_gain", "cautious_change", "cautious_better", "cautious_worse")
NAMES = MEASURE+GOALS+tuple("other_"+k for k in GOALS)
EXTRA = (("gate", "contact"), ("fall", "native"), ("fall", "one-gain-video"),
         ("early-gain", "one-gain"), ("early-camera", "native"))
PAIRS = evaluation.PAIRS+EXTRA


def protocol(root):
    dest = root/"feedback/small"
    base = evaluation.plan(root)
    small = gentle_data.recorded_spec(dest/"archive")
    assert small == gentle_data.recorded_spec(dest/"cross")
    info = dict(base=base, simulation=small, code={k: sha(Path(__file__).with_name(k)) for k in CODES},
                training="Train only on original windows and the larger interventions. Use identical draws.",
                control="An unchanged proposal is available. Break ties in its favor.",
                primary="The effect of increasing versus decreasing closure by 0.10. Use six identical arm paths.",
                intervention="Local foil for the previous full opening and closure. Include clipping at actuator limits.",
                second="All 23 choices and the same goals as the earlier study, plus transfer between source tasks.",
                meaning="Worse or better means a realized difference from the original exceeding 1 mm.",
                rule="Also change the command only when the predicted improvement exceeds 2 mm.",
                margin=MARGIN, tolerance=EPSILON, measures=NAMES, comparisons=PAIRS,
                limits="The same 16 episodes occur in other tests. The extra 16 tasks remain separate.",
                order=evaluation.SEEDS, trees=evaluation.TREES)
    text = json.dumps(info, indent=2, sort_keys=True)+"\n"
    path = dest/"analysis.json"
    if not path.exists():
        path.write_text(text)
    if text != path.read_text():
        raise ValueError("Changed analysis")
    return sha(path)


def contrasts(delta):
    if delta.ndim != 3 or delta.shape[1:] != (len(GRID), 3) or not np.isfinite(delta).all():
        raise ValueError("Expected 23 complete XYZ differences")
    a = delta[:, 1:19].reshape(-1, 3, 6, 3)
    def norm(x):
        return np.linalg.norm(x, axis=-1)
    arm = norm(a[:, :, ::2]-a[:, :, 1::2]).mean((1, 2))
    grip = norm(a[:, 2]-a[:, 1]).mean(1)
    alone = norm(delta[:, 20]-delta[:, 19])
    timing = norm(delta[:, 22]-delta[:, 21])
    return np.column_stack((arm, grip, .5*(arm+grip), alone, timing,
                            norm(delta[:, 1:]).mean(1), norm(delta[:, 0])))


def decision(actual, pref):
    if actual.shape != pref.shape or actual.shape[1:] != (7, len(GRID)):
        raise ValueError("Match every price to a proposed action and goal")
    if not (np.isfinite(pref).all() and np.isfinite(actual).all()):
        raise ValueError("Missing prices")
    selector = pref.argmin(2)
    proposed = pref[:, :, 0]-pref.min(2)
    cautious = np.where(proposed > MARGIN, selector, 0)
    base = actual[:, :, 0]
    opt = actual.min(2)
    def compare(j):
        paid = np.take_along_axis(actual, j[:, :, None], axis=2)[:, :, 0]
        change = base-paid
        return [goal_average(y) for y in (paid-opt, change, j != 0, change > EPSILON, change < -EPSILON)], paid-opt
    primary, gap = compare(selector)
    conservative, _ = compare(cautious)
    return np.column_stack([goal_average(base-opt), *primary, gap[:, 0], gap[:, 1:].mean(1), *conservative])


def assess(q, predicted, goals, prices=None):
    y = q["displacement"]
    if y.shape != predicted.shape:
        raise ValueError("Each branch needs an outcome")
    results = [contrasts(predicted-y)]
    for k, g in goals.items():
        actual = distances_to_goal(y[:, None], g)[:, 0]
        pref = prices[k] if prices is not None else distances_to_goal(predicted[:, None], g)[:, 0]
        results.append(decision(actual, pref))
    return np.column_stack(results)


def score(early, train, test, out, spec, mode="all"):
    out.mkdir(parents=True, exist_ok=True)
    goals = targets(preparation(test))
    raw = {}
    forecasts = {}
    for name, seed, y in evaluation.methods(early, train, test, mode=mode):
        raw.setdefault(name, []).append(assess(test, y, goals))
        forecasts.setdefault(name, []).append(y)
        if seed in (-1, evaluation.SEEDS[-1]):
            print(name, np.mean(raw[name], axis=(0, 1))[[0, 1, 4, 8, 9, 12]].round(4), flush=True)
    entries = {k: np.stack(v) for k, v in raw.items()}
    np.savez_compressed(out/"estimates.npz", spec=spec, names=NAMES, seeds=evaluation.SEEDS,
                        **{k: test[k] for k in ("task", "scene", "call", "cell", "body")},
                        **{"score_"+k: v for k, v in entries.items()},
                        **{"y_"+k: np.stack(v) for k, v in forecasts.items()})
    stats = evaluation.summarize(test, entries, PAIRS, NAMES)
    (out/"statistics.json").write_text(json.dumps(stats, indent=1, allow_nan=False)+"\n")


def run(root, phase):
    spec = protocol(root)
    print("Protocol", spec)
    if phase == "plan":
        return
    early, train, query = evaluation.data(root, phase)
    q = gentle_data.dataset(root, "source" if phase == "transfer" else phase, query)
    dest = root/"feedback/small"/phase
    if phase == "transfer":
        for task in evaluation.ORIGINS:
            one = subset(early, early["task"] != task)
            two = subset(train, train["task"] != task)
            test = subset(q, q["task"] == task)
            score(one, two, test, dest/task, spec, "transfer")
    else:
        score(early, train, q, dest, spec)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("phase", choices=("plan", "source", "pilot", "transfer", "held"))
    a = ap.parse_args()
    run(a.root, a.phase)
