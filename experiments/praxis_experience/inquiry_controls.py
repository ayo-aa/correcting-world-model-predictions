"""Separate the information in a selector from the actions that it collects.

Repeat on new training orders. A diagnostic permutes the selector's commands
within each training task. This keeps each command type equally frequent
while breaking its link to a specific state. This offline diagnostic requires
the finished schedule. A separate control permutes the two video discrepancy
features while keeping their joint distribution within task fixed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import continuation_learning as model
import continuation_inquiry as query
import inquiry_score as acquisition
from continuation_data import sha, visible, check
from continuation_score import SEEDS, METRICS, measure, training
from response_data import subset
from response_memory import distances_to_goal, objectives
from response_score import describe, stable_mix, weighted

FRESH = tuple(map(int, np.random.default_rng(479065).choice(np.arange(100000, 900000), 20, replace=False)))
ALL = SEEDS + FRESH
STRATEGIES = ("random", "alternate", "expected", "camera", "contrast", "motion",
              "wrong-video", "wrong-state", "wrong-expected")
PAIRS = (("expected", "contrast"), ("camera", "contrast"), ("random", "contrast"),
         ("alternate", "contrast"), ("wrong-video", "contrast"), ("motion", "contrast"),
         ("wrong-state", "contrast"), ("wrong-expected", "expected"),
         ("wrong-expected", "wrong-state"), ("random", "wrong-state"))


def freeze(root):
    body = dict(linked=acquisition.plan(root), code=sha(__file__), seeds=ALL, new_orders=FRESH,
                purpose="Exploratory stability checks after inspecting five orders in the source comparison.",
                matched="Permute menu labels or video discrepancy within source task, with a fixed draw per order.",
                camera="Add two observed motion features in place of the video discrepancy in the selector.",
                training="All 64 training episodes, one measured outcome per supplied state.",
                outputs="All scores use the same predictor, fitted without video features.",
                evaluation="Separate variation over orders and paired differences over evaluation groups.",
                methods=STRATEGIES, comparisons=PAIRS,
                limit="The shuffled controls require the full archive or collection schedule.")
    target = root/"selector-checks.json"
    text = json.dumps(body, sort_keys=True, indent=2)+"\n"
    if not target.exists():
        target.write_text(text)
    if target.read_text() != text:
        raise ValueError("Changed selector diagnostics")
    return sha(target)


def permute(tasks, seed):
    g = np.random.default_rng(seed+52581)
    ix = np.arange(len(tasks))
    for name in np.unique(tasks):
        ids = np.flatnonzero(tasks == name)
        ix[ids] = g.permutation(ids)
    return ix


def alternatives(p, shuffled):
    phi, bias, arm = query.basis(p)
    n, a = phi.shape[:2]
    base = phi.reshape(n, a, 7, 9)
    # The first state coordinate equals one and rows are scaled by half.
    # Reuse the current candidate signals so no arm or grip changes here.
    errors = base[:, 0, 0, -2:]*2.
    past = p["past"][:, 1, 0]
    now = p["now"][:, 0]
    vel = np.tanh((now[:, 1:3]-past[:, 1:3])/5.)*now[:, :1]*past[:, :1]
    def replace(z):
        new = base.copy()
        new[..., -2:] = base[..., :1]*z[:, None, None, :]
        return new.reshape(n, a, -1), bias, arm
    return dict(contrast=(phi, bias, arm), camera=query.basis(p, False),
                motion=replace(vel), **{"wrong-video": replace(errors[shuffled])})


def schedule(p, tasks, scenes, seed, lookup):
    ix = permute(tasks, seed)
    variants = alternatives(p, ix)
    order, _ = query.episodes(tasks, scenes, seed)
    fixed = query.fixed(p, order, seed)
    moves = {k: fixed[k] for k in ("random", "alternate")}
    for k, x in variants.items():
        moves[k] = query.choose(x, order, "contrast", lookup)
    moves["expected"] = query.choose(variants["contrast"], order, "expected", lookup)
    moves["wrong-state"] = moves["contrast"][ix]
    moves["wrong-expected"] = moves["expected"][ix]
    assert set(moves) == set(STRATEGIES)
    return moves


def trial(train, test, seed, trees=model.TREES):
    assert set(train["scene"]).isdisjoint(test["scene"])
    a, b = visible(train), visible(test)
    x, z = (model.encode(model.blocks(r), "history") for r in (a, b))
    y = train["displacement"]
    moves = schedule(a, train["task"], train["scene"], seed, lambda i, j: y[i, j].copy())
    w, goal = training(train), objectives(b)
    ids = np.arange(len(x))
    scores = {}
    for name, j in moves.items():
        query_x = model.join(x, model.changes(a, ids, j))
        labels = model.response(y[ids, j], a["request"][ids, j, -1])
        net = model.forest(seed, trees).fit(query_x, labels, sample_weight=w)
        v = model.predict_pooled(net, b, z, True)
        price = distances_to_goal(v[:, None], goal)[:, 0]
        scores[name], _ = measure(test["displacement"], v, price, goal, test["flags"][:, :, 0])
    return moves, scores


def run(root, phase, batch):
    digest = freeze(root)
    if phase == "plan":
        print("Selector checks", digest)
        return
    with np.load(root/"archive.npz", allow_pickle=False) as f:
        data = dict(f)
    check(data, True)
    train = subset(data, data["split"] == "train")
    if phase == "held":
        with np.load(root/"cross.npz", allow_pickle=False) as f:
            data = dict(f)
        check(data, False)
    test = subset(data, data["split"] == ("held" if phase == "held" else "eval"))
    w = stable_mix(test["task"], test["scene"], len(test["task"]))
    path = root/("selector-"+phase)
    path.mkdir(exist_ok=True)
    if batch >= 0:
        with np.load(root/("inquiry-"+phase)/"collection.npz", allow_pickle=False) as known:
            for seed in ALL[5*batch:5*(batch+1)]:
                dest = path/f"order-{seed}.npz"
                if dest.exists():
                    with np.load(dest, allow_pickle=False) as v:
                        assert str(v["spec"]) == digest and int(v["seed"]) == seed
                    continue
                moves, scores = trial(train, test, seed)
                if seed in SEEDS:
                    for k in ("camera", "contrast", "expected", "random", "alternate"):
                        np.testing.assert_array_equal(moves[k], known[f"{k}_query_{seed}"])
                        np.testing.assert_allclose(scores[k], known["score_"+k+"_64"][SEEDS.index(seed)],
                                                   rtol=0., atol=1.e-8)
                tmp = dest.with_suffix(".partial")
                with tmp.open("xb") as out:
                    np.savez_compressed(out, spec=digest, seed=seed, metrics=METRICS, **scores,
                                        **{"actions_"+k: v for k, v in moves.items()})
                tmp.replace(dest)
                print(seed, {k: round(float(weighted(v[:, 3], w)), 3) for k, v in scores.items()}, flush=True)
        return
    data = {k: [] for k in STRATEGIES}
    for seed in ALL:
        with np.load(path/f"order-{seed}.npz", allow_pickle=False) as v:
            assert str(v["spec"]) == digest and int(v["seed"]) == seed
            for k in data:
                data[k].append(v[k])
    results = {}
    for group, ids in (("fresh", slice(len(SEEDS), None)), ("all", slice(None))):
        for metric in ("effect", "decision", "original", "keep", "carry", "arm", "grip"):
            values = {k: np.stack(v)[ids, :, METRICS.index(metric)] for k, v in data.items()}
            for i, j in PAIRS:
                values[i+"__minus__"+j] = values[i]-values[j]
            out = describe(test, {k: v.mean(0) for k, v in values.items()})
            for k, v in values.items():
                s = weighted(v.T, w)
                out[k].update(median=float(np.median(s)), per_order=s.tolist(), sd=float(s.std(ddof=1)),
                              positive_orders=int((s > 1.e-8).sum()), negative_orders=int((s < -1.e-8).sum()))
            results[group+"-"+metric] = out
    (path/"statistics.json").write_text(json.dumps(results, indent=1, allow_nan=False)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("phase", choices=("plan", "source", "held"))
    p.add_argument("--batch", type=int, choices=range(-1, 5), default=-1)
    args = p.parse_args()
    run(args.root, args.phase, args.batch)
