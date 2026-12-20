"""Independently verify full primary episodes, including the two bowl tasks.

Every run reuses recorded commands. Require exact agreement of the joint
positions, velocities, success flag and first hit time. Save the quantities
used in the bowl predicates so the reason for each failure can be audited.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path

import numpy as np

SETTINGS = "63ec5385a80a2e2e55dd72e6dce0ff0a9b05e077c8ced0c17461ecaa9f6012ea"
SPECIAL = ("block_out_of_bowl", "color_block_in_bowl")
COLUMNS = ("distance_mm", "table_mm", "valid_xy", "low", "free", "joint", "grip")


def sha(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def detail(task, data, grip):
    if task.name not in SPECIAL:
        return None
    cube = task.cube_pos(data)
    gap = np.linalg.norm(cube[:2]-task.bowl_xy)
    dz = cube[2]-(task.cfg.table_top_z+task.cfg.cube_size/2)
    if task.name == SPECIAL[0]:
        position = gap > task.out_distance
        low, free = abs(dz) < .01, task.free(data)
        good = task.condition(data, grip)
    else:
        position = task.in_bowl(cube)
        low, free = cube[2]-task.rest[task.target] < .03, task.free_of(data, task.target)
        good = task.goal(data)
    assert bool(good) == bool(position and low and free)
    return [1000.*gap, 1000.*dz, position, low, free, good, grip]


def replay(info):
    from praxis_sim.env import SimEnv
    from praxis_sim.config import from_dict, SimConfig
    root, source, destination, config, strict = info
    path = destination/source.name
    if path.exists():
        with np.load(path, allow_pickle=False) as prior:
            if (str(prior["source"]) != sha(source) or str(prior["code"]) != sha(__file__)
                    or bool(prior["strict"]) != strict or (strict and float(prior["error"]) != 0.)):
                raise ValueError("Prior replay differs")
        return path.name
    with np.load(source, allow_pickle=False) as f:
        meta, summary = (json.loads(str(f[k])) for k in ("metadata", "summary"))
        assert meta["group"] == "primary" and bool(f["finished"])
        n = summary["ticks"]
        q, v, u, grip = f["qpos"], f["qvel"], f["actual"], f["poses"][:, 12]
        assert len(q) == len(v) == n+1 and len(u) == len(grip) == n
    cfg = from_dict(SimConfig, config)
    cfg.task.name = meta["task"]
    cfg.scene.assets_dir = os.environ["PRAXIS_SIM_CACHE"]
    spec = cfg.env_config()
    spec.render = spec.render_overview = False
    rows, error, first = [], 0., None
    with SimEnv(spec) as env:
        obs = env.reset(meta["scene"])
        if env.prompt != meta["prompt"] or env.max_ticks != meta["time_limit"]:
            raise ValueError("Setup mismatch")
        for k in range(n+1):
            if k:
                obs = env.step(u[k-1], float(grip[k-1]))
                if first is None and obs.status.success:
                    first = k
            assert k == obs.tick
            for current, record in ((env.data.qpos, q[k]), (env.data.qvel, v[k])):
                if strict:
                    np.testing.assert_array_equal(current, record)
                diff = np.abs(current-record).max()
                if not np.isfinite(diff):
                    raise ValueError("Invalid state")
                error = max(error, float(diff))
            d = detail(env.task, env.data, obs.grip)
            if d is not None:
                rows.append(d)
        passed = bool(env.summary()["success"]) == bool(summary["success"]) and first == summary["success_tick"]
        if strict and not passed:
            raise ValueError("Outcome mismatch")
        required = int(env.task.hold_ticks)
    tmp = path.with_suffix(".partial")
    with tmp.open("xb") as writer:
        np.savez_compressed(writer, source=sha(source), code=sha(__file__), name=meta["task"], strict=strict,
                            method=meta["method"], case=meta["number"], ticks=n, error=error, matched=passed,
                            hit=-1 if first is None else first, hold=required, columns=COLUMNS,
                            values=np.array(rows, float).reshape(-1, len(COLUMNS)), job=os.getenv("SLURM_JOB_ID", ""))
    tmp.replace(path)
    return path.name


def run(root, input_dir, output, settings, workers=2, strict=True, labels=("raw", "anchor_active")):
    if sha(settings) != SETTINGS or os.getenv("SLURM_JOB_GPUS"):
        raise ValueError("Require a CPU replay with the original settings")
    cfg = json.loads(settings.read_text())["config"]
    paths = []
    for i in range(32):
        for key in labels:
            files = list(input_dir.glob(f"{i:03d}-*-{key}.npz"))
            if len(files) != 1:
                raise ValueError(f"Expected one file for case {i} and method {key}")
            paths.append(files[0])
    output.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for k, name in enumerate(pool.map(replay, [(root, p, output, cfg, strict) for p in paths])):
            print(k+1, name, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "input", "output", "settings"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--labels", nargs="+", default=["raw", "anchor_active"])
    args = ap.parse_args()
    run(args.root, args.input, args.output, args.settings, args.workers, labels=args.labels)
