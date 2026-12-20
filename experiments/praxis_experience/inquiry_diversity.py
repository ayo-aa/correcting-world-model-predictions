"""Test coverage of the grip commands during adaptive data collection.

A fixed schedule, a model assuming an exact forecast and a model observing
real outcomes must each use all four grip modes once in each group of four
training states. A second rule retains adaptive choice on half the states.
The diagnostic seed was selected after inspecting the preceding experiment.
Separate the diagnostic from 20 new orders.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import continuation_inquiry as query
import continuation_learning as model
import inquiry_controls as controls
from continuation_data import check, sha, visible
from continuation_score import training, measure, METRICS
from response_data import subset
from response_memory import distances_to_goal, objectives
from response_score import stable_mix, describe, weighted

NEW = tuple(map(int, np.random.default_rng(65273).choice(np.arange(1100000, 2000000), 20, replace=False)))
EXAMPLE = 875332
MODES = ("random", "alternate", "free", "four-random", "four-prior", "four-seen",
         "four-camera", "half-random", "half-prior", "half-seen")
PAIRS = (("free", "four-seen"), ("four-random", "four-seen"), ("four-prior", "four-seen"),
         ("four-camera", "four-seen"), ("free", "half-seen"), ("half-random", "half-seen"),
         ("half-prior", "half-seen"), ("random", "four-seen"), ("random", "half-seen"),
         ("alternate", "four-seen"), ("alternate", "half-seen"), ("random", "free"))


def freeze(root):
    spec = dict(previous=controls.freeze(root), code=sha(__file__), orders=NEW, selected_example=EXAMPLE,
                purpose="Test how maintaining coverage affects the tail of the selection error.",
                primary="One of each four gripper modes per block, with or without outcome feedback.",
                secondary="Reserve an opening and a closing in every four decisions. Choose the remaining pair.",
                groups="All methods share states. Keep the single diagnostic failure out of the comparison.",
                limits="Exploratory stress test of the same source states. Test tasks remain separate.",
                methods=MODES, comparisons=PAIRS, metrics=METRICS)
    path = root/"grip-coverage.json"
    text = json.dumps(spec, sort_keys=True, indent=2)+"\n"
    if not path.exists():
        path.write_text(text)
    if text != path.read_text():
        raise ValueError("Changed coverage test")
    return sha(path)


def constrained(basis, order, lookup, method, seed):
    if method not in MODES or "-" not in method:
        raise ValueError("Expected a constrained method")
    group, policy = method.split("-")
    phi, prior, arm = basis
    n, size, dim = phi.shape
    assert n == len(order) and size == 25 and n % 4 == 0
    rng = np.random.default_rng(seed+248)
    # A matched direction is available when the action is forced.
    uniform = rng.integers(1, 25, size=n)
    codes = (np.arange(24)//6)
    rotation = rng.integers(0, 2, size=n//4)
    mu, cov = np.zeros(dim), np.eye(dim)*query.PRIOR**2
    chosen = np.empty(n, int)
    for h, i in enumerate(order):
        if h % 4 == 0:
            available = np.ones(4, bool)
        if policy != "random":
            position, k, v = query.response(phi[i], prior[i], arm[i], mu, cov)
            utility, var = query.values(arm[i], v)
        if group == "half" and h % 4 < 2:
            action = 13+6*((rotation[h//4]+h) % 2)+(uniform[h]-1) % 6
        elif policy == "random":
            idx = np.flatnonzero(available[codes])
            action = 1+int(rng.choice(idx))
        else:
            action = 1+int(np.argmax(np.where(available[codes], utility[1:], -np.inf)))
        if group == "four":
            assert available[(action-1)//6]
            available[(action-1)//6] = False
        chosen[i] = action
        if policy != "random":
            measured = position[action] if policy == "prior" else lookup(int(i), int(action))
            mu, cov = query.update(mu, cov, arm[i, action], position[action], k[action], var[action], measured)
    return chosen


def trial(train, test, seed, trees=model.TREES):
    a, b = visible(train), visible(test)
    x, z = (model.encode(model.blocks(r), "history") for r in (a, b))
    n = len(x)
    assert set(train["scene"]).isdisjoint(test["scene"])
    order, _ = query.episodes(train["task"], train["scene"], seed)
    full = query.basis(a)
    camera = query.basis(a, False)
    fixed = query.fixed(a, order, seed)
    ids = np.arange(n)
    y = train["displacement"]
    def read(i, j):
        return y[i, j].copy()
    sched = {k: fixed[k] for k in ("random", "alternate")}
    sched["free"] = query.choose(full, order, "contrast", read)
    w, goals = training(train), objectives(b)
    results = {}
    for mode in MODES:
        if mode not in sched:
            basis = camera if mode == "four-camera" else full
            sched[mode] = constrained(basis, order, read, mode, seed)
        j = sched[mode]
        train_x = model.join(x, model.changes(a, ids, j))
        train_y = model.response(y[ids, j], a["request"][ids, j, -1])
        net = model.forest(seed, trees).fit(train_x, train_y, sample_weight=w)
        pred = model.predict_pooled(net, b, z, True)
        price = distances_to_goal(pred[:, None], goals)[:, 0]
        results[mode], _ = measure(test["displacement"], pred, price, goals, test["flags"][:, :, 0])
    return results, sched


def run(root, phase, batch):
    digest = freeze(root)
    if phase == "plan":
        print("Study", digest)
        return
    with np.load(root/"archive.npz", allow_pickle=False) as f:
        p = dict(f)
    check(p, True)
    train = subset(p, p["split"] == "train")
    if phase == "held":
        with np.load(root/"cross.npz", allow_pickle=False) as f:
            p = dict(f)
        check(p, False)
    test = subset(p, p["split"] == ("held" if phase == "held" else "eval"))
    dest = root/("diversity-"+phase)
    dest.mkdir(exist_ok=True)
    w = stable_mix(test["task"], test["scene"], len(test["scene"]))
    if batch >= 0:
        for seed in ((EXAMPLE,) if batch == 0 else NEW[5*(batch-1):5*batch]):
            path = dest/f"order-{seed}.npz"
            if path.exists():
                with np.load(path, allow_pickle=False) as z:
                    assert str(z["spec"]) == digest and int(z["seed"]) == seed
                continue
            results, actions = trial(train, test, seed)
            if seed == EXAMPLE:
                file = root/("selector-"+phase)/f"order-{seed}.npz"
                with np.load(file, allow_pickle=False) as r:
                    np.testing.assert_array_equal(r["actions_contrast"], actions["free"])
                    np.testing.assert_allclose(r["contrast"], results["free"], rtol=0., atol=1.e-8)
            tmp = path.with_suffix(".partial")
            with tmp.open("xb") as f:
                np.savez_compressed(f, spec=digest, seed=seed, metrics=METRICS, **results,
                                    **{"actions_"+k: v for k, v in actions.items()})
            tmp.replace(path)
            print(seed, {k: round(float(weighted(v[:, 3], w)), 3) for k, v in results.items()}, flush=True)
        return
    all_data = {k: [] for k in MODES}
    for seed in NEW:
        with np.load(dest/f"order-{seed}.npz", allow_pickle=False) as data:
            assert str(data["spec"]) == digest and int(data["seed"]) == seed
            for k in MODES:
                all_data[k].append(data[k])
    stats = {}
    for metric in ("arm", "grip", "effect", "original", "decision", "keep", "carry"):
        x = {k: np.stack(v)[:, :, METRICS.index(metric)] for k, v in all_data.items()}
        for i, j in PAIRS:
            x[i+"__minus__"+j] = x[i]-x[j]
        result = describe(test, {k: v.mean(0) for k, v in x.items()})
        for k, v in x.items():
            a = weighted(v.T, w)
            result[k].update(per_order=a.tolist(), median=float(np.median(a)), sd=float(a.std(ddof=1)),
                             positive_orders=int((a > 1.e-8).sum()), negative_orders=int((a < -1.e-8).sum()))
        stats[metric] = result
    (dest/"statistics.json").write_text(json.dumps(stats, indent=1, allow_nan=False)+"\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("phase", choices=("plan", "source", "held"))
    ap.add_argument("--batch", type=int, choices=range(-1, 5), default=-1)
    opt = ap.parse_args()
    run(opt.root, opt.phase, opt.batch)
