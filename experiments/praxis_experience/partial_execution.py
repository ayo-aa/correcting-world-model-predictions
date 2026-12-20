"""Measure the consequences of changing an unfinished Praxis movement.

An ordinary prefix advances the physical state by nine control ticks. Every
continuation, including the recorded continuation, starts at that new state.
Only the evaluator restores a snapshot. Track terminal events at every tick.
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

from arm_branches import verify_frame
from contact_sweep import GRIPS, H, SAMPLES, identify, contact, schedule, sha
from cpu_factorial import freeze as freeze_sampling, filename
from local_branches import restore, snap
from loop_plan import SETTINGS_SHA
import praxis_factorial as split

CUT = 9
END = CUT+H
TEST = tuple((g, m) for g in range(4) for m in range(1, 7))
GRID = ((0, 0),) + TEST
CELLS = (0, 1, 2, 3)
CODES = ("partial_execution.py", "arm_branches.py", "contact_sweep.py",
         "grip_replay.py", "local_branches.py", "loop_plan.py", "praxis_factorial.py")


def freeze(out):
    out.mkdir(parents=True, exist_ok=True)
    sample = freeze_sampling(out/"generation")
    spec = dict(prefix=CUT, end=END, observe=SAMPLES, actions=GRID, cells=CELLS, grip=GRIPS,
                code={k: sha(Path(__file__).with_name(k)) for k in CODES}, sampling=sample,
                decision="The controller sees measurements up to and including tick 9 and the original plan.",
                eligible="Require all 21 original commands and their recorded outcomes.",
                unit="One source call or one distinct draw in a held task. Group draws by scene and task.",
                check="Reproduce the original continuation. Compare all changed movements at the same horizon.",
                failure="Report at tick 12 and at first failure. Record all bad rows, IK misses and successes.")
    path = out/"protocol.json"
    text = json.dumps(spec, indent=2, sort_keys=True)+"\n"
    if not path.exists():
        path.write_text(text)
    if path.read_text() != text:
        raise ValueError("Changed plan")
    return sha(path), sample


def schedule_after(cmd):
    if cmd.shape != (H, 13) or not np.isfinite(cmd).all():
        raise ValueError("Expected 12 remaining commands")
    # The shared scheduler also constructs early/late timing controls.
    # Edge padding is read only by the unused timing controls.
    u, g = schedule(np.pad(cmd[:, :12], ((0, 8), (0, 0)), mode="edge"), cmd[:, 12])
    poses = np.stack([u[m] for _, m in GRID])
    grip = np.stack([g[k] for k, _ in GRID])
    np.testing.assert_array_equal(poses[0], cmd[:, :12])
    np.testing.assert_array_equal(grip[0], cmd[:, 12])
    return poses, grip


def branch(env, cmd, body, lookup, expected):
    """Record the reference last so the enclosing replay can advance directly."""
    poses, grips = schedule_after(cmd)
    ref = snap(env)
    n, m = len(GRID), len(body)
    xyz = np.zeros((n, H+1, m, 3), float)
    flags = np.zeros((n, H+1, 4), bool)
    pad = np.zeros((n, H+1, m), np.uint8)
    hand = np.zeros((n, H, 4))
    xyz[:, 0] = env.data.xpos[body]
    pad[:, 0] = contact(env.data, lookup)
    flags[:, 0, :2] = env.task.status.failed, env.task.status.success
    for j in (*range(1, n), 0):
        restore(env, ref)
        for i, (a, b) in enumerate(zip(poses[j], grips[j], strict=True), 1):
            obs = env.step(a, float(b))
            xyz[j, i] = env.data.xpos[body]
            flags[j, i] = (env.task.status.failed, env.task.status.success,
                           env.arm.ik_misses > ref[3], env.arm.bad_rows > ref[4])
            hand[j, i-1, :3] = obs.ee_pose[:3]
            hand[j, i-1, 3] = obs.grip
            pad[j, i] = contact(env.data, lookup)
            if j == 0:
                expected(i, obs)
    if not np.isfinite(xyz).all() or not np.isfinite(hand).all():
        raise ValueError("Invalid state")
    if np.array_equal(grips[1], grips[7]):
        for field in (xyz, hand, flags, pad):
            np.testing.assert_array_equal(field[1:7], field[7:13])
    return dict(positions=xyz, contacts=pad, events=flags, outcome=hand,
                initial=split.digest(ref[0]))


def bodies(env):
    names = split.names_for(env)
    body = [env.model.body(k).id for k in names]
    return names, body, identify(env, names)


def history(env, tape, info):
    env.reset(info["scene"])
    assert env.prompt == str(tape["prompt"]) and info["passed"]
    assert info["digest"] == str(tape["original_sha"]) and info["maximum_error"] == 0.
    names, body, lookup = bodies(env)
    assert names == info["names"][:len(names)]
    records = []
    verify_frame(env, tape, 0, body)
    for k, (t, n) in enumerate(zip(tape["start"], tape["length"], strict=True)):
        assert env.tick_count == t
        pose, grip = tape["pose"][t:t+n], tape["grip"][t:t+n]
        def check(i, obs):
            verify_frame(env, tape, t+CUT+i, body)
        def advance(i):
            env.step(pose[i], float(grip[i]))
            verify_frame(env, tape, t+i+1, body)
        if n >= END:
            for i in range(CUT):
                advance(i)
            cmd = np.column_stack((pose[CUT:END], grip[CUT:END]))
            row = branch(env, cmd, body, lookup, check)
            records.append(dict(**row, call=k, tick=t+CUT, cell=0))
            for i in range(END, n):
                advance(i)
        else:
            for i in range(n):
                advance(i)
    assert env.tick_count == info["ticks"] and bool(env.summary()["success"]) == info["success"]
    assert len(records) == (tape["length"] >= END).sum()
    return names, records


def crossed(env, tape, info):
    names, body, lookup = bodies(env)
    np.testing.assert_array_equal(names, tape["objects"])
    np.testing.assert_array_equal(split.CELLS, tape["cells"])
    assert split.digest(tape["initial"]) == info["initial"]
    assert len(tape["prefix"]) == info["offset"] == 21+24*(info["call"]-1)
    records = []
    for cell in CELLS:
        env.reset(info["scene"])
        assert env.prompt == info["prompt"]
        for u in tape["prefix"]:
            env.step(u[:12], float(u[12]))
        np.testing.assert_array_equal(split.state(env), tape["initial"])
        def check(i, obs):
            j = CUT+i
            np.testing.assert_array_equal(env.data.xpos[body], tape["positions"][cell, j])
            np.testing.assert_array_equal(obs.ee_pose, tape["hand"][cell, j])
            assert obs.grip == tape["grip"][cell, j]
            assert env.task.status.failed == tape["failed"][cell, j]
            assert env.task.status.success == tape["success"][cell, j]
        cmd = tape["commands"][cell]
        for i, u in enumerate(cmd[:CUT], 1):
            check(i-CUT, env.step(u[:12], float(u[12])))
        row = branch(env, cmd[CUT:END], body, lookup, check)
        records.append(dict(**row, call=info["call"], tick=info["offset"]+CUT, cell=cell))
        for i, u in enumerate(cmd[END:], END+1):
            check(i-CUT, env.step(u[:12], float(u[12])))
        assert split.digest(split.state(env)) == tape["final"][cell]
    return names, records


def episode(job):
    from praxis_sim.config import SimConfig, from_dict
    from praxis_sim.env import SimEnv
    path, dest, cfg, kind, digest, sample = job
    start = time.monotonic()
    data_hash = sha(path)
    if dest.exists():
        with np.load(dest, allow_pickle=False) as x:
            if str(x["protocol"]) != digest or str(x["source"]) != data_hash:
                raise ValueError("Stale evidence")
        return path.name, "cached"
    if shutil.disk_usage(dest.parent).free < 8*1024**3:
        raise OSError("Check available space")
    with np.load(path, allow_pickle=False) as src:
        info = json.loads(str(src["info" if kind == "archive" else "metadata"]))
        keys = ("prefix", "commands", "initial", "final", "cells", "positions", "hand", "grip",
                "success", "failed", "objects")
        tape = dict(src) if kind == "archive" else {k: src[k] for k in keys}
    if kind == "cross":
        assert info["protocol"] == sample and path.name == filename(info["task"], info["scene"], info["call"])
    sim = from_dict(SimConfig, cfg)
    sim.task.name = info["task"]
    sim.scene.assets_dir = os.environ["PRAXIS_SIM_CACHE"]
    scene = sim.env_config()
    scene.render = False
    with SimEnv(scene) as env:
        names, records = (history if kind == "archive" else crossed)(env, tape, info)
    pack = {k: np.stack([r[k] for r in records]) for k in records[0]}
    tmp = dest.with_suffix("."+os.environ.get("SLURM_JOB_ID", "local")+".partial")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **pack, objects=names, task=info["task"], scene=info["scene"],
                            verified=True, protocol=digest, actions=GRID, source=data_hash,
                            job=os.environ.get("SLURM_JOB_ID", "local"))
    tmp.replace(dest)
    return path.name, len(records), len(records)*len(GRID), round(time.monotonic()-start, 2)


def run(root, out, kind, workers, limit):
    path = root/"runs"/"option-b-capture-v2"/"settings.json"
    if sha(path) != SETTINGS_SHA:
        raise ValueError("Unknown configuration")
    if os.environ.get("SLURM_JOB_GPUS") or not 0 < workers <= int(os.environ.get("SLURM_CPUS_PER_TASK", workers)):
        raise ValueError("Check CPU allocation")
    cfg = json.loads(path.read_text())["config"]
    folder = root/"runs"/("experience-tapes-v1" if kind == "archive" else "experience-cross-v1")
    digest, sample = freeze(out/kind)
    files = sorted(folder.glob("*.npz"), key=lambda f: (int(f.stem.split("-")[1]), f.name))
    assert files and (kind != "archive" or len(files) == 88)
    if limit is not None:
        files = files[:limit]
    jobs = [(p, out/kind/p.name, cfg, kind, digest, sample) for p in files]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, item in enumerate(pool.map(episode, jobs), 1):
            print(i, *item, flush=True)
    print("Verified", len(files), "calls or episodes", digest, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("kind", choices=("archive", "cross"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    run(a.root, a.output, a.kind, a.workers, a.limit)
