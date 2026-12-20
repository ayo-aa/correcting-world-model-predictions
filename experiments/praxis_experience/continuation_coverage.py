"""Disentangle supervision, pairing, duplicating the plan and learning differences.

A learner trained only on original commands always sees two identical paths
if both the reference and candidate are inputs. The candidate-only control
removes this path duplication. For a fixed number of observations we compare
two paired movements per state against exactly the same menu assignments
spread over twice as many states. The command paths depend on their scenes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import continuation_learning as model
from continuation_data import check, visible, sha
from continuation_score import protocol, SEEDS, METRICS, training, measure
from response_data import subset
from response_memory import objectives, distances_to_goal
from response_score import describe, outcomes

PAIRS = (("native", "random"), ("native-ref", "native"), ("random-ref", "random"),
         ("grip-paired", "grip-wide"), ("arm-paired", "arm-wide"), ("both-paired", "both-wide"),
         ("random", "all"), ("random-ref", "all-ref"),
         ("plain", "aligned"), ("residual", "residual-aligned"),
         ("plain", "residual"), ("aligned", "residual-aligned"))


def freeze(root):
    body = dict(analysis=protocol(root), code=sha(__file__), seeds=SEEDS, comparisons=PAIRS,
                same_learner="All sparse and full pooled comparisons use identical estimator settings.",
                reference="Drop the original future path and grip from shared state features in candidate-only controls.",
                assignment="One label per state, or multiple labels at fewer states, with matched menu assignments.",
                count="1020 training outcomes per order for sparse comparisons and 25500 for full supervision.",
                metrics=METRICS,
                aligned="Append weighted command differences to panel targets during tree construction.",
                motivation="https://arxiv.org/html/2608.24885v1",
                inference="Use history through tick nine. Keep test results and future goals unavailable during fit.",
                qualification="Matched menu labels preserve relative offsets. Absolute commands depend on the state.")
    target = root/"coverage.json"
    text = json.dumps(body, sort_keys=True, indent=2)+"\n"
    if not target.exists():
        target.write_text(text)
    if text != target.read_text():
        raise ValueError("Study specification changed")
    return sha(target)


def candidate_state(p):
    z = model.blocks(p)
    # Keep the current fingertip, orientation and finger measurement. Candidate
    # trajectory summaries are provided separately in changes().
    assert z["hand"].shape[1] == 32
    z["hand"] = z["hand"][:, :8]
    return model.encode(z, "history")


def allocations(n, seed):
    if n % 4:
        raise ValueError("Need a multiple of four training states")
    rng = np.random.default_rng(seed+252)
    parts = dict(native=model.rows_for(n, "native", seed), random=model.rows_for(n, "one", seed),
                 all=model.rows_for(n, "full", seed))
    for mode in ("grip", "arm", "both"):
        width = 4 if mode == "both" else 2
        size = n//width
        states = rng.permutation(n).reshape(size, width)
        direction = rng.integers(0, 6, size=size)
        sign = direction ^ 1
        grip = rng.integers(0, 4, size=size)
        if mode == "grip":
            action = np.column_stack([13+direction, 19+direction])
        elif mode == "arm":
            action = np.column_stack([1+6*grip+direction, 1+6*grip+sign])
        else:
            action = np.column_stack([13+direction, 19+direction, 13+sign, 19+sign])
        action = np.take_along_axis(action, rng.random(action.shape).argsort(1), axis=1).reshape(-1)
        parts[mode+"-paired"] = (np.repeat(states[:, 0], width), action)
        parts[mode+"-wide"] = (states.ravel(), action)
    return parts


def pooled(a, b, x, z, truth, weights, exposure, seed, trees):
    i, move = exposure
    design = model.join(x[i], model.changes(a, i, move))
    target = model.response(truth[i, move], a["request"][i, move, -1])
    reg = model.forest(seed, trees).fit(design, target, sample_weight=weights[i])
    return model.predict_pooled(reg, b, z, True)


def aligned_targets(y, aligned):
    """Give endpoint error total weight one and effect error total weight one."""
    base = model.flat(y)
    if not aligned:
        return base
    arm, grip = outcomes(y[:, 1:])
    arm = model.flat(arm)
    grip = model.flat(grip)
    return model.join(base, np.sqrt(.5*base.shape[1]/arm.shape[1])*arm,
                      np.sqrt(.5*base.shape[1]/grip.shape[1])*grip)


def predictors(a, b, truth, weights, seed, allocations_by_name, trees, mode):
    history = [model.encode(model.blocks(z), "history") for z in (a, b)]
    if mode in ("sparse", "dense"):
        simple = [candidate_state(p) for p in (a, b)]
        for key, decision in allocations_by_name.items():
            if (mode == "dense") != (key == "all"):
                continue
            y = pooled(a, b, *simple, truth, weights, decision, seed, trees)
            yield key, y
            if key in ("native", "random", "all"):
                yield key+"-ref", pooled(a, b, *history, truth, weights, decision, seed, trees)
    elif mode == "align":
        train = model.rules(a)["gated"]
        test = model.rules(b)["gated"]
        for baseline, raw in (("", truth), ("residual", truth-train)):
            for aligned in (False, True):
                name = ("residual-" if baseline else "")+"aligned" if aligned else (baseline or "plain")
                design = aligned_targets(raw, aligned)
                fit = model.forest(seed, trees).fit(history[0], design, sample_weight=weights)
                y = fit.predict(history[1])[:, :model.K*3].reshape(-1, model.K, 3)
                yield name, y+test if baseline else y
    else:
        raise ValueError("Unknown study")


def run(root, phase, mode, seeds=SEEDS, trees=model.TREES):
    digest = freeze(root)
    print("Study", digest, phase, mode, flush=True)
    if phase == "plan":
        return
    with np.load(root/"archive.npz", allow_pickle=False) as f:
        p = dict(f)
    check(p, True)
    train = subset(p, p["split"] == "train")
    if phase == "held":
        with np.load(root/"cross.npz", allow_pickle=False) as f:
            p = dict(f)
        check(p, False)
    group = "eval" if phase == "source" else phase
    test = subset(p, p["split"] == group)
    assert set(train["scene"]).isdisjoint(test["scene"])
    a, b = visible(train), visible(test)
    w = training(train)
    goal, y = objectives(b), train["displacement"]
    out = root/("coverage-"+phase)
    out.mkdir(exist_ok=True)
    if mode != "summarize":
        records = {}
        for seed in seeds:
            policy = allocations(len(y), seed)
            for name, v in predictors(a, b, y, w, seed, policy, trees, mode):
                pref = distances_to_goal(v[:, None], goal)[:, 0]
                score, _ = measure(test["displacement"], v, pref, goal, test["flags"][:, :, 0])
                records.setdefault(name, []).append(score)
                print(seed, name, score[:, [3, 6, 8]].mean(0).round(3), flush=True)
        np.savez_compressed(out/(mode+".npz"), **{k: np.stack(t) for k, t in records.items()},
                            protocol=digest, seeds=seeds, trees=trees)
    values = {}
    for m in ("sparse", "align", "dense"):
        path = out/(m+".npz")
        if not path.exists():
            continue
        with np.load(path, allow_pickle=False) as f:
            assert str(f["protocol"]) == digest and int(f["trees"]) == trees
            np.testing.assert_array_equal(f["seeds"], seeds)
            for k in f.files:
                if k not in ("protocol", "seeds", "trees"):
                    values[k] = f[k].mean(0)
    if not values:
        raise ValueError("No scored trials")
    result = {}
    for j, metric in enumerate(METRICS):
        a = {k: v[:, j] for k, v in values.items()}
        for before, after in PAIRS:
            if before in a and after in a:
                a[before+"__minus__"+after] = a[before]-a[after]
        result[metric] = describe(test, a)
    (out/"statistics.json").write_text(json.dumps(result, indent=1, allow_nan=False)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("phase", choices=("plan", "pilot", "source", "held"))
    p.add_argument("mode", choices=("sparse", "align", "dense", "summarize"))
    args = p.parse_args()
    run(args.root, args.phase, args.mode)
