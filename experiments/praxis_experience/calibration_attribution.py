"""Decompose the replay effect by the original, unshifted outcome.

Each original tape identifies one episode. The same episode recurs in 14
settings, each evaluated under four changes. The main interval in the parent
protocol conditions on the tapes. This additional sensitivity analysis also
resamples the eight original layouts within each task. The incomplete crossing
uses the same product of multiplicities for every compared method.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from calibration_rollout import SOURCES, sha

METHODS = ("raw", "constant", "ordinary", "anchor_fixed", "context", "anchor_active",
           "pair_fixed", "three_active", "oracle")


def summarize(y, x, nominal):
    """Separate recovery of a damaged tape from gains on originally failed tapes."""
    good = {}
    for name, flag in (("all", np.ones_like(nominal, dtype=bool)),
                       ("original_success", nominal == 1), ("original_failure", nominal == 0)):
        a, b = y[flag], x[flag]
        good[name] = dict(n=int(b.size), before=int(a.sum()), after=int(b.sum()),
                          gains=int(np.sum((1.-a)*b)), losses=int(np.sum(a*(1.-b))))
        assert good[name]["after"]-good[name]["before"] == good[name]["gains"]-good[name]["losses"]
    good["disagreements"] = int((x != nominal).sum())
    return good


def crossed(values, indices, tasks, scenes, repeats=20000):
    """Cross-resample settings and evaluation layouts, holding task weight fixed."""
    rng = np.random.default_rng(853021)
    matrices = []
    for task in SOURCES:
        sel = tasks == task
        u, i = np.unique(indices[sel], return_inverse=True)
        s, j = np.unique(scenes[sel], return_inverse=True)
        assert len(u) == 16 and len(s) == 8
        grid = np.zeros((len(u), len(s), values.shape[1]))
        mask = np.zeros((len(u), len(s)))
        grid[i, j] = values[sel]
        mask[i, j] = 1.
        assert np.all(mask.sum(0) == 14) and np.all(mask.sum(1) == 7)
        left = rng.multinomial(len(u), np.full(len(u), 1/len(u)), size=repeats)
        right = rng.multinomial(len(s), np.full(len(s), 1/len(s)), size=repeats)
        w = left[:, :, None]*right[:, None, :]*mask
        den = w.sum((1, 2))
        assert den.min() > 0.
        matrices.append(np.einsum("mij,ijk->mk", w, grid)/den[:, None])
    return np.mean(matrices, axis=0)


def audit(root):
    path = root/"cal-score-recorded"/"paired.npz"
    with np.load(path, allow_pickle=False) as f:
        names = list(f["labels"])
        vals = f["values"]
        task, scene, index = f["task"], f["scene"], f["index"]
        assert np.all(f["primary"])
        hit = vals[..., list(f["fields"]).index("success")]
        assert list(f["families"])[1:5] == ["base", "reach", "wrist", "mixed"]
    ref = hit[:, 0, names.index("raw")]
    assert np.all(hit[:, 1:5, names.index("oracle")] == ref[:, None])
    y = hit[:, 1:5, names.index("raw")]
    nominal = np.broadcast_to(ref[:, None], y.shape)
    tapes = []
    for t in SOURCES:
        for s in sorted(set(scene[task == t])):
            mask = (task == t) & (scene == s)
            assert mask.sum() == 14
            key = f"{t}-{int(s)}"
            with np.load(root/"tapes"/(key+".npz"), allow_pickle=False) as f:
                meta = json.loads(str(f["info"]))
                assert meta["success_match"] and meta["passed"] and np.all(ref[mask] == int(meta["success"]))
                assert meta["name"] == key
                record = dict(task=t, scene=int(s), original=int(meta["success"]), ticks=meta["ticks"],
                              job=str(meta["job"]), gpu=meta["gpu"], original_sha=meta["digest"])
            record["methods"] = {k: summarize(y[mask], hit[mask, 1:5, names.index(k)],
                                               nominal[mask])["all"] for k in METHODS}
            tapes.append(record)
    tab = {k: summarize(y, hit[:, 1:5, names.index(k)], nominal) for k in METHODS}
    ordinary = {k: summarize(ref, hit[:, 0, names.index(k)], ref) for k in METHODS}
    successes = hit[:, 1:5].mean(axis=1)
    draws = crossed(successes, index, task, scene)
    pairs = {}
    for a, b in (("raw", "anchor_active"), ("raw", "pair_fixed"), ("anchor_fixed", "anchor_active"),
                 ("context", "anchor_active"), ("anchor_active", "pair_fixed"),
                 ("ordinary", "anchor_active"), ("raw", "oracle")):
        ia, ib = names.index(a), names.index(b)
        dy = successes[:, ib]-successes[:, ia]
        delta = draws[:, ib]-draws[:, ia]
        tape = [dy[(task == r["task"]) & (scene == r["scene"])].mean() for r in tapes]
        kept = (np.sum(tape)-np.asarray(tape))/(len(tape)-1)
        pairs[a+"-to-"+b] = dict(mean=float(dy.mean()), crossed=np.quantile(delta, [.025, .975]).tolist(),
            leave_one_tape_out=[float(kept.min()), float(kept.max())],
            positive=int(np.sum(np.asarray(tape) > 0)), negative=int(np.sum(np.asarray(tape) < 0)),
            tied=int(np.sum(np.asarray(tape) == 0)))
    return dict(input_sha=sha(path), method_sha=sha(__file__), tapes=tapes, shifted=tab,
                normal=ordinary, sensitivity=pairs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    result = audit(a.root)
    a.out.mkdir(exist_ok=True)
    (a.out/"attribution.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print("jobs", sorted(set(t["job"] for t in result["tapes"])))
    for key in ("raw", "anchor_active", "pair_fixed"):
        print(key, result["shifted"][key])
    for key, d in result["sensitivity"].items():
        print(key, np.round(np.array([d["mean"], *d["crossed"], *d["leave_one_tape_out"]])*100, 2),
              d["positive"], d["negative"], d["tied"])
