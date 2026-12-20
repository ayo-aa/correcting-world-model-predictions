"""Measure the value of choosing two tests in response to the current arm.

For each shared first Praxis proposal, exchange the two subsequent experiments
among the 16 combinations of four settings and four additional disturbances.
Every recipient observes only its own arm. Its inference, optimization and
available adjustments stay the same. Every permutation uses each sequence
once. An exact average over all donor choices provides the comparison.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np
from challenge_model import design, factors, measure, update
from challenge_policy import LABELS
from challenge_worlds import NEW, FAMILIES, SEEDS, assignment, perturb
from challenge_score import prior_data
from grip_replay import initial_state
from loop_plan import sha
from stream_policy import get_plan
from transfer_moves import (METHODS, BASES, RADIUS, adjust, freeze as check_parent,
                            objective, optimize)

TARGET = "third_disagreement"
REFERENCE = "three_spread"
INDEX = [FAMILIES.index(k) for k in NEW]
GROUP = 16


def freeze(root, out):
    prev, transfer = check_parent(root, root/"challenge-eval", root/"transfer-reach", "held")
    spec = dict(earlier=prev, transfer=transfer, study=sha(__file__), group=NEW, seeds=SEEDS["held"],
        action=TARGET, fixed=REFERENCE, donors="All 16 sequences with identical first H100 action",
        primary="Final horizontal miss distance, average of two opposite targets, mm",
        secondary="Fraction reaching within 5 mm, also 2 and 10 mm",
        contrast="Difference between own diagnostic sequence and mean across all choices with replacement",
        unit="Resample 24 first proposals. Each group retains four settings and four disturbances.",
        control="Compare with fixed sequence on exactly the same settings.",
        warning="Post hoc exchange on earlier trials. This is a descriptive comparison.")
    out.mkdir(parents=True, exist_ok=True)
    f = out/"protocol.json"
    text = json.dumps(spec, indent=1, sort_keys=True)+"\n"
    if f.exists() and f.read_text() != text:
        raise ValueError("Changed matched comparison")
    f.write_text(text)
    return prev, transfer, sha(f)


def donors(root, prev):
    rows = {}
    for seed in SEEDS["held"]:
        origin = assignment("held", seed)[0]
        with np.load(root/"challenge-eval"/f"scored-{seed}.npz", allow_pickle=False) as f:
            assert str(f["protocol"]) == prev and int(f["seed"]) == seed
            ids = f["probes"][INDEX, LABELS.index(TARGET)]
        for j, label in enumerate(NEW):
            choice = tuple(int(x) for x in ids[j])
            assert choice[0] == 0 and all(1 <= c <= 10 for c in choice[1:])
            rows.setdefault(origin, []).append((seed, label, choice))
    assert len(rows) == 24 and {len(x) for x in rows.values()} == {GROUP}
    return rows


def one(job):
    from praxis_sim.config import from_dict, SimConfig
    from praxis_sim.env import SimEnv
    root, out, seed, group, spec, transfer, coef = job
    dst = out/f"test-{seed}.npz"
    first, _, task, scene = assignment("held", seed)
    assert all(assignment("held", s)[0] == first for s, _, _ in group)
    start, moves, hand, noise, path, source = prior_data(root, "held", seed)
    sets, inverse = np.unique([ids for _, _, ids in group], axis=0, return_inverse=True)
    support = design(coef, start, moves)
    models = []
    for ids in sets:
        config = tuple(int(i) for i in ids)
        prior = factors(support, config)
        models.append([update(prior, measure(support, config, hand[ix], noise)) for ix in INDEX])
    with np.load(path, allow_pickle=False) as f:
        u, obs = f["query"][0], f["pose"]
    targets = objective(seed, u)[1:]
    q = design(coef, obs, adjust(u, BASES*RADIUS))
    pred = np.stack([np.stack([m.predict(q)[:, -1] for m in fit]) for fit in models])
    xy, _ = optimize(pred, targets)
    assert xy.shape == (len(sets), len(NEW), 2, 2)
    cfg = from_dict(SimConfig, json.loads((root/"settings.json").read_text())["config"])
    cfg.scene.assets_dir = os.environ["PRAXIS_SIM_CACHE"]
    cfg.task.name = task
    s = cfg.env_config()
    s.render = False
    distance = np.zeros(xy.shape[:-1])
    executions = 0
    with SimEnv(s) as sim:
        np.testing.assert_array_equal(sim.reset(scene).ee_pose, obs)
        state = initial_state(sim)
        for j, label in enumerate(NEW):
            cache = {}
            for a in range(len(sets)):
                for b, target in enumerate(targets):
                    key = tuple(xy[a, j, b])
                    if key not in cache:
                        command = adjust(u, xy[a, j, b])
                        sent = perturb(seed, label, command[:, :12])
                        sim.reset(scene)
                        np.testing.assert_array_equal(initial_state(sim), state)
                        for pose, grip in zip(sent, command[:, -1], strict=True):
                            o = sim.step(pose, float(grip))
                        r = sim.summary()
                        if r["bad_rows"] or r["ik_misses"] or r["object_off_table"]:
                            raise ValueError(f"Invalid run {seed}, {label}, {key}")
                        cache[key] = o.ee_pose[:2].astype(float)*1000.
                    distance[a, j, b] = np.linalg.norm(cache[key]-target)
            executions += len(cache)
    all_d = distance[inverse].transpose(1, 0, 2)
    own = [next(i for i, (s, k, _) in enumerate(group) if s == seed and k == label) for label in NEW]
    with np.load(root/"transfer-reach"/f"reach-{seed}.npz", allow_pickle=False) as f:
        assert str(f["protocol"]) == transfer and str(f["source"]) == source
        original = f["distance"][INDEX, METHODS.index(TARGET), 1:]
        fixed = f["distance"][INDEX, METHODS.index(REFERENCE), 1:]
        np.testing.assert_array_equal(xy[inverse[own], np.arange(4)], f["xy"][INDEX, METHODS.index(TARGET), 1:])
        np.testing.assert_allclose(all_d[np.arange(4), own], original, rtol=0., atol=1.e-10)
    with dst.with_suffix(".partial").open("wb") as f:
        np.savez_compressed(f, seed=seed, origin=first, task=task, own=own, choices=sets, inverse=inverse,
                            spec=spec, distance=all_d, fixed=fixed, executions=executions, source=source)
    dst.with_suffix(".partial").replace(dst)
    return seed, executions


def main(root, out, workers, limit):
    prev, transfer, spec = freeze(root, out)
    groups = donors(root, prev)
    _, coef, _ = get_plan(root/"stream-plan")
    todo = [(root, out, seed, groups[assignment("held", seed)[0]], spec, transfer, coef)
            for seed in SEEDS["held"][:limit] if not (out/f"test-{seed}.npz").exists()]
    print("Specification", spec, len(todo))
    if todo:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for row in pool.map(one, todo):
                print(*row, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--limit", type=int, default=96)
    a = p.parse_args()
    main(a.root, a.out, a.workers, a.limit)
