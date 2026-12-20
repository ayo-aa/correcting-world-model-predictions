"""Estimate whether purposeful interaction improves transfer to different tasks.

Each study keeps the training states and the number of outcomes fixed. The
five data-collection orders are repetitions of the same environments. Average
the scores of these individual models before computing paired differences.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import continuation_learning as model
from continuation_data import check, sha, visible
from continuation_inquiry import STRATEGIES, select
from continuation_score import METRICS, SEEDS, protocol, training, measure
from response_data import subset
from response_score import describe
from response_memory import objectives, distances_to_goal

STAGES = (16, 64)
CONTRASTS = (
    ("native", "random"), ("balanced", "contrast"), ("random", "contrast"),
    ("expected", "contrast"), ("uncertain", "contrast"), ("camera", "contrast"),
    ("camera_expected", "camera"), ("camera_expected", "expected"),
    ("closed", "contrast"), ("alternate", "contrast"), ("reverse", "contrast"),
)
PRIMARY = "history"


def plan(out):
    spec = dict(source=protocol(out),
                code={k: sha(Path(__file__).with_name(k)) for k in ("inquiry_score.py", "continuation_inquiry.py")},
                question="Does choosing one continuation teach more about later action effects?",
                training="Logged states at tick 9. One simulator outcome per state. Interleave two tasks.",
                geometry="Fingertip path, current hand, image association and past movement.",
                update="Logistic fraction with a Gaussian linearization. Queries reduce local contrast variance.",
                learner="Same 96-tree model for every schedule. Train on robot history without imagined frames.",
                isolation="Hold the later predictor fixed in form. Only the selector can use Praxis video error.",
                episode_counts=STAGES, methods=STRATEGIES, seeds=SEEDS,
                comparisons=CONTRASTS, primary="expected-to-contrast at 64 episodes for arm and grip effect error.",
                additional="Compare the strongest simple controls and decision errors, and report failures.",
                held="16 tasks with no correction training. Each has 3 scenes, 2 calls and 4 proposals.",
                source_check="Evaluate previously examined source tasks separately.",
                caveat="The collection policy receives fresh logged contexts. Its choices do not change later inputs.")
    path = out/"inquiry.json"
    text = json.dumps(spec, sort_keys=True, indent=2)+"\n"
    if not path.exists():
        path.write_text(text)
    if text != path.read_text():
        raise ValueError("Collection plan changed")
    return sha(path)


def training_set(a, schedules, count, name, order, cuts):
    n = cuts[count-1]
    # Sorting ensures the estimator receives the same row order across policies,
    # matching the other single-action fit when all episodes are available.
    ix = np.sort(order[:n])
    p = subset(visible(a), ix)
    labels = schedules[name][ix]
    measured = a["displacement"][ix, labels]
    weights = training(subset({k: a[k] for k in ("task", "scene", "split")}, ix))
    return p, ix, labels, measured, weights


def evaluate(train, test, out, stages=STAGES, seeds=SEEDS, trees=model.TREES):
    assert set(train["scene"]).isdisjoint(set(test["scene"]))
    assert set(train["split"]) == {"train"}
    a, b = visible(train), visible(test)
    x = model.encode(model.blocks(a), PRIMARY)
    z = model.encode(model.blocks(b), PRIMARY)
    goal = objectives(b)
    n = len(x)
    def read(i, j):
        return train["displacement"][i, j].copy()
    records, result = {}, {}
    for seed in seeds:
        schedules, order, cuts = select(a, train["task"], train["scene"], seed, read)
        records[f"order_{seed}"] = order
        records[f"cuts_{seed}"] = cuts
        for name in STRATEGIES:
            idx = schedules[name]
            assert idx.shape == (n,) and ((idx >= 0) & (idx < model.K)).all()
            records[f"{name}_query_{seed}"] = idx
            for stage in stages:
                key = f"{name}_{stage}"
                p, rows, j, measured, w = training_set(train, schedules, stage, name, order, cuts)
                sample = np.arange(len(j))
                design = model.join(x[rows], model.changes(p, sample, j))
                y = model.response(measured, p["request"][sample, j, -1])
                fit = model.forest(seed, trees).fit(design, y, sample_weight=w)
                pred = model.predict_pooled(fit, b, z, True)
                pref = distances_to_goal(pred[:, None], goal)[:, 0]
                score, choice = measure(test["displacement"], pred, pref, goal, test["flags"][:, :, 0])
                result.setdefault(key, []).append(score)
                records[f"{key}_choice_{seed}"] = choice
                records[f"{key}_prediction_{seed}"] = pred
            print(seed, name, "queries", np.bincount((idx+5)//6, minlength=5),
                  "mean", score[:, [3, 6, 8]].mean(0).round(3), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    stats = {}
    for j, metric in enumerate(METRICS):
        values = {k: np.mean(x, axis=0)[:, j] for k, x in result.items()}
        for count in stages:
            for one, two in CONTRASTS:
                label = f"{one}__minus__{two}_{count}"
                values[label] = values[f"{one}_{count}"]-values[f"{two}_{count}"]
        for k in STRATEGIES:
            if len(stages) > 1:
                values[k+"__learning"] = values[f"{k}_{stages[0]}"]-values[f"{k}_{stages[-1]}"]
        stats[metric] = describe(test, values)
    records.update({"score_"+k: np.stack(v) for k, v in result.items()})
    records.update(metrics=METRICS, seeds=seeds, stages=stages)
    for k in ("task", "scene", "call", "cell"):
        records[k] = test[k]
        records["training_"+k] = train[k]
    np.savez_compressed(out/"collection.npz", **records)
    (out/"statistics.json").write_text(json.dumps(stats, indent=1, allow_nan=False)+"\n")
    return stats


def run(root, phase):
    print("Plan", plan(root), flush=True)
    if phase == "plan":
        return
    with np.load(root/"archive.npz", allow_pickle=False) as f:
        a = dict(f)
    check(a, True)
    train = subset(a, a["split"] == "train")
    if phase == "held":
        with np.load(root/"cross.npz", allow_pickle=False) as f:
            a = dict(f)
        check(a, False)
    target = "eval" if phase == "source" else phase
    q = subset(a, a["split"] == target)
    return evaluate(train, q, root/("inquiry-"+phase))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path)
    ap.add_argument("phase", choices=("plan", "pilot", "source", "held"))
    opt = ap.parse_args()
    run(opt.directory, opt.phase)
