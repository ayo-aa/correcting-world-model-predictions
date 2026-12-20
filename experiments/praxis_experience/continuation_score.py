"""Evaluate the information from a prefix before completing a movement.

The prospective comparison uses 16 held tasks. Source tasks are exploratory.
No result of a continuation is accessible at decision time. Sharing a sample
of the same scene across alternative videos does not create independent trials.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import continuation_learning as model
from continuation_data import (IMAGES, IMAGINED, check, freeze, sha, visible, NEW_TASKS)
from response_data import subset
from response_memory import objectives, distances_to_goal
from response_score import assess, describe, MEASURES, stable_mix, REPLICATIONS, UNCERTAINTY_SEED

FILES = ("continuation_score.py", "continuation_learning.py", "continuation_data.py",
         "color_evidence.py", "image_tracks.py", "response_data.py", "response_score.py",
         "response_memory.py")
METRICS = MEASURES+("original", "selected", "untouched", "opportunity", "improvement", "failure", "change")
SEEDS = model.SEEDS+(56129, 78321)
COMPARISONS = (
    ("panel-now", "panel-history"), ("panel-recent", "panel-history"),
    ("panel-history", "panel-future"), ("panel-history", "panel-error"),
    ("panel-future", "panel-error"), ("panel-raw", "panel-error"),
    ("panel-none", "panel-error"), ("panel-reversed", "panel-error"),
    ("panel-unscaled", "panel-error"), ("native-now", "native-history"),
    ("native-history", "native-error"), ("native-unscaled", "native-error"),
    ("native-error", "one-error"), ("one-error", "panel-error"),
    ("native-history", "one-history"), ("one-history", "panel-history"),
    ("one-history", "one-error"), ("still", "panel-error"), ("gated", "panel-error"),
)


def protocol(out):
    out.mkdir(parents=True, exist_ok=True)
    body = dict(code={k: sha(Path(__file__).with_name(k)) for k in FILES},
                outcomes=freeze(out/"generation")[0], observed=IMAGES, imagined=IMAGINED,
                training="1020 decisions, 64 source episodes. The 120 pilot cases remain separate.",
                reference="251 complete source decisions common to all methods. Exploratory.",
                main="384 distinct proposals, four per call, two calls per layout, three layouts per held task.",
                held=NEW_TASKS, seeds=SEEDS, estimators=model.TREES, measures=METRICS,
                effect="Average opposed arm contrasts across four grip modes, then average with open-close error.",
                decisions="Reveal keep and carry goals after estimation. Compare predicted distance to each goal.",
                alternatives="24 tests exclude the unmodified proposal. Secondary decision includes it.",
                primary="Compare panel-history to panel-error on action effects. Also test panel-now to panel-history.",
                acquisition="One native or one random suffix per training state. Average five runs after scoring.",
                panel="Fit all 25 continuations for each state. Do not pool this estimate with the one-action trial.",
                reading="Use the exterior color nearest the requested path. Score the nearest actual object.",
                controls="Raw and error contain identical information. Zero and reversed error are stress tests.",
                inference="Resample scene IDs in the source comparison and tasks in the held suite.",
                bootstrap=[REPLICATIONS, UNCERTAINTY_SEED], comparisons=COMPARISONS,
                limits="This forecast uses a short physical history. It does not test retention after a reset.")
    target = out/"plan.json"
    text = json.dumps(body, sort_keys=True, indent=2)+"\n"
    if not target.exists():
        target.write_text(text)
    if target.read_text() != text:
        raise ValueError("Changed analysis")
    return sha(target)


def training(p):
    assert set(p["split"]) == {"train"}
    return stable_mix(p["task"], p["scene"], len(p["scene"]))*len(p["scene"])


def fitted(p, q, weights, supplied, designs, seeds=SEEDS, trees=model.TREES):
    """Keep query labels inaccessible to the learner. Yield each draw separately."""
    a, b = model.blocks(p), model.blocks(q)
    for name, pred in model.rules(q).items():
        yield name, -1, pred
    for method in designs:
        modes = ("history", "error") if method == "one" else model.FEATURES+("unscaled",)
        for name in modes:
            view = "error" if name == "unscaled" else name
            transformed = name != "unscaled"
            x, y = model.encode(a, view), model.encode(b, view)
            for seed in seeds:
                if method == "panel":
                    net = model.fit_panel(p, x, supplied["displacement"], weights, seed, transformed, trees)
                    if name == "error":
                        for label, shift in (("none", 0.), ("reversed", -1.)):
                            alt = model.encode(b, view, shift*b["error"])
                            yield method+"-"+label, seed, model.predict_panel(net, q, alt)
                    v = model.predict_panel(net, q, y, transformed)
                else:
                    truth = supplied["nominal"] if method == "native" else supplied["displacement"]
                    net = model.fit_pooled(p, x, truth, weights, method, seed, transformed, trees)
                    v = model.predict_pooled(net, q, y, True, transformed)
                if not np.isfinite(v).all():
                    raise ValueError("Nonfinite predictions")
                yield method+"-"+name, seed, v


def goal_average(x):
    return .5*(x[:, 0]+x[:, 1:].mean(1))


def measure(truth, pred, pref, goal, failure):
    """Score selecting among 24 new actions, then adding the original action."""
    n = len(pred)
    price = distances_to_goal(truth[:, None], goal)[:, 0]
    value, _ = assess(truth[:, 1:], price[:, :, 1:], pred[:, None, 1:], pref[:, None, :, 1:])
    choose = pref.argmin(-1)
    rows = np.arange(n)[:, None]
    paid = price[rows, np.arange(7)[None], choose]
    solved = price.min(-1)
    before = price[:, :, 0]
    original = np.linalg.norm(pred[:, 0]-truth[:, 0], axis=-1)
    result = np.column_stack((value[:, 0], original, goal_average(paid-solved), goal_average(before),
                              goal_average(before-solved), goal_average(before-paid),
                              goal_average(failure[rows, choose]), goal_average(choose > 0)))

    assert np.isfinite(result).all()
    return result, choose


def summarize(p, scores, names, out):
    result = {}
    for j, metric in enumerate(names):
        entries = {k: v[:, j] for k, v in scores.items()}
        for one, two in COMPARISONS:
            if one in scores and two in scores:
                entries[one+"__minus__"+two] = scores[one][:, j]-scores[two][:, j]
        result[metric] = describe(p, entries)
    (out/"statistics.json").write_text(json.dumps(result, indent=1, allow_nan=False)+"\n")
    return result


def evaluate(train, test, out, native_only=False, seeds=SEEDS, trees=model.TREES):
    weights = training(train)
    assert set(train["scene"]).isdisjoint(set(test["scene"]))
    p, q = visible(train), visible(test)
    goals = objectives(q)
    methods = ["native"] if native_only else ["native", "one", "panel"]
    fields = ["nominal"] if native_only else ["nominal", "displacement"]
    labels = {k: train[k] for k in fields}
    metrics = ("original",) if native_only else METRICS
    out.mkdir(parents=True, exist_ok=True)
    raw, samples, pred, selected = {}, {}, {}, {}
    for method, seed, v in fitted(p, q, weights, labels, methods, seeds, trees):
        if native_only:
            data = np.linalg.norm(v[:, 0]-test["nominal"], axis=-1, keepdims=True)
        else:
            pref = distances_to_goal(v[:, None], goals)[:, 0]
            data, choice = measure(test["displacement"], v, pref, goals, test["flags"][:, :, 0])
            selected.setdefault(method, []).append(choice)
            if method in ("panel-error", "panel-history", "one-error", "native-error", "panel-now"):
                for suffix in ("terminal", "instructed"):
                    extra, _ = measure(test[suffix], v, pref, goals, test["flags"][:, :, 0])
                    samples.setdefault(method+"-"+suffix, []).append(extra)
        samples.setdefault(method, []).append(data)
        pred.setdefault(method, []).append(v if not native_only else v[:, :1])
        if seed == seeds[-1] or seed == -1:
            print(method, "mean", np.round(np.mean(samples[method], axis=(0, 1)), 3), flush=True)
    for k, values in samples.items():
        raw["scores_"+k] = np.stack(values)
    for k, values in pred.items():
        raw["pred_"+k] = np.stack(values)
    for k, values in selected.items():
        raw["chosen_"+k] = np.stack(values)
    for k in ("task", "scene", "call", "cell", "body", "target", "tracked", "job", "color"):
        raw[k] = test[k]
    raw.update(metrics=metrics, seeds=seeds, trees=trees, goals=goals)
    np.savez_compressed(out/"decisions.npz", **raw)
    scores = {k: np.mean(values, axis=0) for k, values in samples.items()}
    return summarize(test, scores, metrics, out)


def run(root, phase):
    print("Analysis", protocol(root), flush=True)
    if phase == "plan":
        return
    native = phase.startswith("native")
    kind = "native" if native else "archive"
    with np.load(root/(kind+".npz"), allow_pickle=False) as f:
        a = dict(f)
    check(a, True)
    train = subset(a, a["split"] == "train")
    if phase == "held":
        with np.load(root/"cross.npz", allow_pickle=False) as f:
            a = dict(f)
        check(a, False)
        test = subset(a, a["split"] == "held")
    else:
        group = "pilot" if phase.endswith("pilot") else "eval"
        test = subset(a, a["split"] == group)
    return evaluate(train, test, root/phase, native_only=native)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("phase", choices=("plan", "native-pilot", "native-source", "pilot", "source", "held"))
    a = p.parse_args()
    run(a.root, a.phase)
