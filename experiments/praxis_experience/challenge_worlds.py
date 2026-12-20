"""Test whether a previous experiment can hide an unfamiliar physical response.

Draw new calibration settings and query layouts. Commands from archived H100
episodes serve as the ordinary prior movement. These 24 commands come from
trials outside training and the earlier path-selection study. Every simulated
branch begins with a fresh reset. The predictor sees only its selected results.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import shutil
import time
import numpy as np

from calibration_map import HOME, UNIT
from grip_replay import initial_state
from loop_plan import SETTINGS_SHA, NEW_TASKS, ORIGINS, sha
from stream_worlds import CONDITIONS, QUERY, NOISE, support, target, distortion

NEW = ("shear", "coupling", "relaxation", "edge")
FAMILIES = CONDITIONS+NEW
INPUTS = (*range(2000, 2004), *range(2200, 2208))
SEEDS = {"pilot": tuple(range(17000, 17002)), "held": tuple(range(17100, 17196))}


def assignment(mode, seed):
    i = SEEDS[mode].index(seed)
    j = i//2 % len(INPUTS)
    first = ORIGINS[i % 2]+"-"+str(INPUTS[j])
    alternative = ORIGINS[i % 2]+"-"+str(INPUTS[(j+5) % len(INPUTS)])
    # All 16 target tasks occur six times, three per source task.
    task = NEW_TASKS[(5*i+i//16) % 16]
    scene = seed+2500
    return first, alternative, task, scene


def perturb(seed, label, u):
    if label in CONDITIONS:
        return distortion(seed, label, u)
    if label not in NEW:
        raise ValueError("Unknown setting")
    rng = np.random.default_rng([1219711, seed, NEW.index(label)])
    alpha = rng.uniform(-np.pi, np.pi)
    a = np.array([np.cos(alpha), np.sin(alpha)])
    b = np.array([-a[1], a[0]])
    p = (u[:, :2]-HOME)/UNIT
    out = np.array(u, dtype=float, copy=True)
    if label == "shear":
        # A displacement along one axis causes a shift along the perpendicular axis.
        d = rng.uniform(10., 17.)*np.outer(p@a, b)
    elif label == "coupling":
        # The position shift from rotating the wrist grows with extension.
        w = u[:, 3:12].reshape(-1, 3, 3)[:, :2, :2]
        home = np.array([[1., 1.], [1., -1.]])/np.sqrt(2.)
        d = rng.uniform(14., 22.)*np.linalg.norm(p, axis=1)[:, None]*((w-home)@a)
    elif label == "relaxation":
        # A family of continuous servo response times.
        decay = rng.uniform(.37, .62)
        v = u[:, :2].copy()
        for tick in range(1, len(v)):
            v[tick] = (1.-decay)*u[tick, :2]+decay*v[tick-1]
        d = 1000.*(v-u[:, :2])
    else:
        # The arm enters a new response region only at sufficient reach.
        direction = rng.uniform(-.45, .45)
        extent = p@np.array([np.cos(direction), np.sin(direction)])
        gate = np.clip((extent-rng.uniform(.38, .76))/.32, 0., 1.)
        d = rng.uniform(6., 14.)*np.outer(gate, a)
    out[:, :2] += .001*d
    return out


def measure(sim, scene, actions, seed):
    start = sim.reset(scene)
    state = initial_state(sim)
    def execute(label, u):
        sim.reset(scene)
        np.testing.assert_array_equal(initial_state(sim), state)
        rows = perturb(seed, label, u[:, :12])
        ix = np.arange(len(u))
        if label == "lag":
            ix = (ix-2).clip(0)
        np.testing.assert_array_equal(rows[:, 2:], u[ix, 2:12])
        result = []
        for q, g in zip(rows, u[:, 12], strict=True):
            obs = sim.step(q, float(g))
            result.append(obs.ee_pose)
        r = sim.summary()
        assert r["ticks"] == len(u)
        return np.stack(result), [r["ik_misses"], r["bad_rows"], int(r["object_off_table"])]
    record = [execute(k, u) for k in FAMILIES for u in actions]
    hand, flags = map(np.stack, zip(*record, strict=True))
    h, f = execute("normal", actions[0])
    np.testing.assert_array_equal(hand[0], h)
    np.testing.assert_array_equal(flags[0], f)
    assert np.isfinite(hand).all()
    return (start.ee_pose, hand.reshape(len(FAMILIES), *actions.shape[:2], 7),
            flags.reshape(len(FAMILIES), len(actions), 3))


def generate(job):
    from praxis_sim.config import from_dict, SimConfig
    from praxis_sim.env import SimEnv
    root, out, cfg, mode, seed = job
    t0 = time.monotonic()
    if shutil.disk_usage(root).free < 3*1024**3:
        raise OSError("Storage reserve")
    first, alt, task, scene = assignment(mode, seed)
    name, origin = first.rsplit("-", 1)
    def env(label):
        c = from_dict(SimConfig, cfg)
        c.task.name = label
        c.scene.assets_dir = os.environ["PRAXIS_SIM_CACHE"]
        spec = c.env_config()
        spec.render = False
        return SimEnv(spec)
    commands, hashes = support(root, (first, alt))
    with env(name) as sim:
        start, previous, flags = measure(sim, int(origin), commands, seed)
    with env(task) as sim:
        q = target(sim, scene, cfg)
        pose, y, checks = measure(sim, scene, q, seed)
    sensor = np.random.default_rng([501589, seed]).normal(0., NOISE, (4, 36, 2))
    path = out/f"trial-{seed}.npz"
    if path.exists():
        raise FileExistsError(path)
    with path.with_suffix(".partial").open("wb") as f:
        np.savez_compressed(f, seed=seed, mode=mode, source=first, other=alt, task=task, scene=scene,
            families=FAMILIES, labels=QUERY, code=sha(__file__), hashes=hashes, noise=sensor,
            start=start, moves=commands, hand=previous, support_flags=flags,
            pose=pose, query=q, measured=y, query_flags=checks)
    path.with_suffix(".partial").replace(path)
    return seed, first, task, int(flags.sum()), int(checks.sum()), round(time.monotonic()-t0, 2)


def run(root, out, mode, workers):
    cfg = root/"settings.json"
    assert sha(cfg) == SETTINGS_SHA
    params = json.loads(cfg.read_text())["config"]
    out.mkdir(exist_ok=True, parents=True)
    todo = [(root, out, params, mode, s) for s in SEEDS[mode] if not (out/f"trial-{s}.npz").exists()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for item in pool.map(generate, todo):
            print(*item, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--mode", choices=SEEDS, default="pilot")
    a = p.parse_args()
    run(a.root, a.out, a.mode, a.workers)
