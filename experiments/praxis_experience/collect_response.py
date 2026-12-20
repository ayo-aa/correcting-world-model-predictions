"""Collect matched action outcomes under independent pad and arm changes.

Each file covers one actual episode. Reconstruct its unaltered history first,
save all sensor values before any counterfactual execution, and compare the
nominal outcome and a reversed-order replay with the original. Keep simulator
events for scoring and training targets, separate from model observations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

import numpy as np

from local_branches import snap, restore
from loop_plan import SETTINGS_SHA
from praxis_factorial import names_for, state, digest
from response_design import (GROUP, GROUPS, HISTORY, HORIZON as H, WORLDS,
                             FIT, MAX_OBJECTS as K, choices, deliver)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def episode_jobs(root, groups, method):
    for family in groups:
        for task in GROUPS[family]:
            if method == "cross":
                for s in (4012, 4013, 4016):
                    yield root / "experience-cross-v1" / f"{task}-{s}-4.npz"
            else:
                for f in sorted((root / "experience-loop-v2").glob(f"*-{task}-*-{method}.npz")):
                    with np.load(f, allow_pickle=False) as z:
                        if json.loads(str(z["metadata"]))["group"] in ("primary", "source"):
                            yield f


def read_trace(path):
    with np.load(path, allow_pickle=False) as r:
        m = json.loads(str(r["metadata"]))
        if "prefix" in r:
            assert m["call"] == 4 and m["offset"] == 93
            u = np.vstack((r["prefix"], r["commands"][0]))
            checks = {93: (m["initial"], r["positions"][0], r["hand"][0])}
            with np.load(path.with_name(path.stem[:-1]+"3.npz"), allow_pickle=False) as p:
                np.testing.assert_array_equal(p["prefix"], u[:69])
                np.testing.assert_array_equal(p["commands"][0], u[69:93])
                checks[69] = (json.loads(str(p["metadata"]))["initial"],
                              p["positions"][0], p["hand"][0])
            starts = [21, 45, 57, 69, 81, 93, 105]
            return m, u, starts, checks, None, "cross"
        assert bool(r["finished"]) and m["group"] in ("primary", "source")
        u = np.column_stack((r["actual"], r["poses"][:, 12]))
        starts = [int(t+offset) for t, n, *_ in r["steps"]
                  for offset in (0, 12) if t+offset >= HISTORY and n >= offset+H]
        return m, u, starts, {}, (r["qpos"], r["qvel"]), m["method"]


def snapshot(env):
    extra = {k: deepcopy(getattr(env.task, k)) for k in ("wrong", "wrong_ticks")
             if hasattr(env.task, k)}
    return snap(env), extra


def reset_branch(env, record):
    ref, extra = record
    restore(env, ref)
    for k, v in extra.items():
        setattr(env.task, k, deepcopy(v))


def sensors(env, obs, bodies):
    return np.r_[obs.ee_pose[:3], obs.grip, env.arm.pinch(), obs.ee_pose[3:]], env.data.xpos[bodies].copy()


def contacts(env, pads, geometry):
    code = np.zeros(len(geometry), np.uint8)
    checked = 0
    for hit in env.data.contact:
        a, b = map(int, hit.geom)
        for obj, pad in ((a, b), (b, a)):
            if obj not in geometry or pad not in pads:
                continue
            if abs(float(hit.friction[0]) - env.model.geom_friction[pad, 0]) > 1.e-7:
                raise ValueError("Contact coefficient differs from requested coefficient")
            code[geometry[obj]] |= pads[pad]
            checked += 1
    return code, checked


def trace(env, source, strict, limit):
    m, u, ticks, checks, reference, kind = read_trace(source)
    obs = env.reset(m["scene"])
    assert env.prompt == m["prompt"]
    names = names_for(env)
    bodies = [env.model.body(o).id for o in names]
    geometry = {env.model.geom(o).id: j for j, o in enumerate(names)}
    assert 0 < len(geometry) == len(names) <= K
    pads = {int(g): (1 if "left" in name else 2) for g, name in env.task._pad_ids.items()}
    ids = sorted(pads)
    assert len(ids) == 4 and set(pads.values()) == {1, 2}
    assert min(env.model.geom_priority[ids]) > max(env.model.geom_priority[list(geometry)])
    ordinary = env.model.geom_friction[ids, 0].copy()
    size = env.model.geom_size[list(geometry)].copy()
    target = env.task._ids.get("cube_body", -1)
    target = bodies.index(target) if target in bodies else -1
    if limit:
        ticks = ticks[:limit]
    h, p, records, touch, status = [], [], {}, [], []
    for t in range(len(u)+1):
        if t in checks and strict:
            assert digest(state(env)) == checks[t][0]
        if reference is not None and strict:
            np.testing.assert_array_equal(env.data.qpos, reference[0][t])
            np.testing.assert_array_equal(env.data.qvel, reference[1][t])
        hand, obj = sensors(env, obs, bodies)
        h.append(hand)
        p.append(obj)
        touch.append(contacts(env, pads, geometry)[0])
        status.append(bool(obs.status.success))
        if t in ticks:
            records[t] = snapshot(env)
        if t < len(u):
            obs = env.step(u[t, :12], float(u[t, 12]))
    h, p = np.array(h), np.array(p)
    if strict:
        for t, (_, xyz, ee) in checks.items():
            np.testing.assert_array_equal(p[t:t+25], xyz)
            np.testing.assert_array_equal(h[t:t+25, :3], ee[:, :3])
    # Queries with fully new conditions are generated only for held-out tasks.
    tasksplit = GROUP[m["task"]]
    worlds = [WORLDS[i] for i in FIT] if tasksplit in ("train", "validation") else list(WORLDS)
    data = []
    total_checks = 0
    try:
        for i, t in enumerate(ticks):
            pre = u[t-HISTORY:t]
            seq = u[t:t+H]  # Never read the next call when advancing a proposal.
            sign = -1 if u[t:t+H, 12].mean() >= .5 else 1
            request = choices(seq, sign)
            achieved = []
            for lag, mu in worlds:
                env.model.geom_friction[ids, 0] = ordinary * mu
                block = deliver(pre, request, lag)
                outcomes = []
                for actual in block:
                    reset_branch(env, records[t])
                    out = execute(env, actual, pads, geometry, bodies, records[t][0])
                    total_checks += out[-1]
                    outcomes.append(out[:-1])
                achieved.append(tuple(np.stack(a) for a in zip(*outcomes, strict=True)))
            env.model.geom_friction[ids, 0] = ordinary
            ys, xyz, pad, flags = [np.stack(a) for a in zip(*achieved, strict=True)]
            # Counterfactual branches may leave derived quantities stale until
            # mj_step. Always use the original trace to read the initial state.
            np.testing.assert_array_equal(ys[0, 0], h[t+1:t+H+1])
            np.testing.assert_array_equal(xyz[0, 0], p[t+1:t+H+1])
            np.testing.assert_array_equal(pad[0, 0], touch[t+1:t+H+1])
            reset_branch(env, records[t])
            again = execute(env, request[0], pads, geometry, bodies, records[t][0])
            for x, y in zip((ys, xyz, pad, flags), again[:-1], strict=True):
                np.testing.assert_array_equal(x[0, 0], y)
            data.append((t, h[t-HISTORY:t+1], p[t-HISTORY:t+1], pre, request, ys, xyz,
                         pad, touch[t], flags, status[t], digest(records[t][0][0])))
    finally:
        env.model.geom_friction[ids, 0] = ordinary
    keys = ("tick", "prior_hand", "prior_obj", "past", "requested", "hand", "obj",
            "touch", "touch0", "flags", "already", "state_sha")
    values = {k: np.stack(col) for k, col in zip(keys, zip(*data, strict=True), strict=True)}
    for key, a in values.items():
        if np.issubdtype(a.dtype, np.floating):
            if not np.isfinite(a).all():
                raise ValueError(f"Nonfinite {key}")
            values[key] = a.astype("f4")
    return dict(**values, task=m["task"], scene=m["scene"], method=kind, group=tasksplit,
                worlds=worlds, objects=names, size=size, target=target, verified=strict,
                coefficient_checks=total_checks, nominal_pad=ordinary, source_hash=sha(source),
                collection_job=os.environ.get("SLURM_JOB_ID", "local"))


def execute(env, actual, pads, geometry, bodies, ref):
    hands, positions, codes, verified = [], [], [], 0
    for r in actual:
        obs = env.step(r[:12], float(r[12]))
        h, x = sensors(env, obs, bodies)
        code, checked = contacts(env, pads, geometry)
        hands.append(h)
        positions.append(x)
        codes.append(code)
        verified += checked
    flags = (obs.status.success, obs.status.failed, env.arm.ik_misses > ref[3],
             env.arm.bad_rows > ref[4], env.task.condition(env.data, obs.grip))
    return np.stack(hands), np.stack(positions), np.stack(codes), np.asarray(flags), verified


def collect(job):
    from praxis_sim.config import from_dict, SimConfig
    from praxis_sim.env import SimEnv
    config, src, out, strict, limit = job
    dest = out / src.name
    if shutil.disk_usage(out).free < 3 * 1024**3:
        raise OSError("Insufficient free disk space")
    cfg = from_dict(SimConfig, config)
    cfg.task.name = read_trace(src)[0]["task"]
    cfg.scene.assets_dir = os.environ["PRAXIS_SIM_CACHE"]
    scene = cfg.env_config()
    scene.render = False
    with SimEnv(scene) as env:
        data = trace(env, src, strict, limit)
    part = dest.with_suffix(".partial")
    with part.open("xb") as f:
        np.savez_compressed(f, **data)
    part.replace(dest)
    return src.name, len(data["tick"]), data["coefficient_checks"], data["flags"][..., 2:4].sum().item()


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("settings", type=Path)
    parser.add_argument("runs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--groups", nargs="+", choices=list(GROUPS), required=True)
    parser.add_argument("--methods", nargs="+", default=["cross", "nominal"],
                        choices=("cross", "nominal", "raw", "normal_active", "pair_fixed", "context", "anchor_active"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--local-smoke", action="store_true")
    args = parser.parse_args()
    assert sha(args.settings) == SETTINGS_SHA
    assert not os.environ.get("SLURM_JOB_GPUS")
    assert args.workers <= int(os.environ.get("SLURM_CPUS_PER_TASK", args.workers))
    files = [p for m in args.methods for p in episode_jobs(args.runs, args.groups, m)]
    assert len(files) == len(set(files)) > 0 and all(f.is_file() for f in files)
    if args.local_smoke:
        files = files[:2]
    args.out.mkdir(exist_ok=False, parents=True)
    config = json.loads(args.settings.read_text())["config"]
    work = [(config, f, args.out, not args.local_smoke, int(args.local_smoke)) for f in files]
    print("episodes", len(files), args.groups, args.methods, flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for n, r in enumerate(pool.map(collect, work), 1):
            print(n, *r, flush=True)
    report = dict(episodes=[f.name for f in files], groups=args.groups, methods=args.methods,
                  verified=not args.local_smoke, code=sha(Path(__file__)),
                  design=sha(Path(__file__).with_name("response_design.py")))
    (args.out / "complete.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    run()
