"""Replay the exact H100 states with controlled grip and translation interventions.

Contact codes identify the two finger pads separately and any external support.
The original command and every base pair are also checked against the previous
branch collection. The four grip schedules include the native request, a floor
at the initial requested closure, fully open fingers and fully closed fingers.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np

from arm_branches import PROBES, QUERY, perturb, verify_frame
from local_branches import snap, restore

H = 12
GRIPS = ("native", "floor", "open", "closed")
RADII = (6, 18, 24)
NAMES = ("native",) + QUERY + tuple(k+str(s) for s in RADII for k in QUERY[:6])
GRID = tuple((i, j) for i in range(len(GRIPS)) for j in range(len(NAMES) if i == 0 else 9))
SAMPLES = (6, 12)


def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def plan():
    names = ("arm_branches.py", "grip_replay.py", "local_branches.py", "contact_sweep.py")
    return dict(code={k: sha(Path(__file__).with_name(k)) for k in names},
        horizon=H, sensors=SAMPLES, controls=GRIPS, moves=NAMES, combinations=GRID,
        goal="Characterize how changes in contact affect local physical responses to arm movements",
        terms="Native and no additional opening differ only where finger closure drops below its initial request.",
        trials="Hold the arm trajectory fixed across each grip intervention at the same saved state.",
        inference="All movements at a single state share its history. Resample by paired episode seed.",
        scoring="Read contacts only for analysis. Use grip commands and sensor history at decision time.")


def schedule(poses, grip):
    u = perturb(poses)
    native = np.concatenate([u[:1], u[len(PROBES):]])[:, :H]
    shifts = native[1:7, :, :3]-native[:1, :, :3]
    variants = [native]
    for mm in RADII:
        extra = native[1:7].copy()
        extra[:, :, :3] = native[0, :, :3]+(mm/12.)*shifts
        variants.append(extra)
    actions = np.concatenate(variants)
    g = np.asarray(grip[:H], float).reshape(H)
    alternatives = np.stack([g, np.maximum(g, g[0]), np.zeros(H), np.ones(H)])
    assert actions.shape == (len(NAMES), H, 12)
    np.testing.assert_array_equal(actions[:, 0], np.broadcast_to(poses[0], actions[:, 0].shape))
    return actions, alternatives


def identify(env, names):
    pads = {k: 1 if "left" in v else 2 for k, v in env.task._pad_ids.items()}
    pick = {env.model.geom(n).id: i for i, n in enumerate(names)}
    arms = set(range(env.model.ngeom))
    for i in tuple(arms):
        if not env.model.body(int(env.model.geom_bodyid[i])).name.startswith(("g/", "link", "attachment")):
            arms.discard(i)
    return pads, pick, arms


def contact(data, lookup):
    pads, pick, robot = lookup
    values = np.zeros(len(pick), np.uint8)
    for row in data.contact:
        for src, dst in ((row.geom1, row.geom2), (row.geom2, row.geom1)):
            if src in pick:
                values[pick[src]] |= pads.get(dst, 8 if dst in robot else 4)
    return values


def sweep(env, tape, tick, pose, grip, body, lookup, key, audit=True):
    ref = snap(env)
    u, signals = schedule(pose, grip)
    shape = (len(GRID), len(SAMPLES))
    xyz = np.empty(shape+(len(body), 3), np.float32)
    hand = np.empty(shape+(4,), np.float32)
    pad = np.empty((len(GRID), H+1, len(body)), np.uint8)
    pad[:, 0] = contact(env.data, lookup)
    flags = np.zeros((len(GRID), 3), bool)
    for j, (g, a) in enumerate(GRID):
        restore(env, ref)
        for h, row in enumerate(u[a], 1):
            obs = env.step(row, float(signals[g, h-1]))
            if j == 0 and audit:
                verify_frame(env, tape, tick+h, body)
            pad[j, h] = contact(env.data, lookup)
            if h in SAMPLES:
                k = SAMPLES.index(h)
                xyz[j, k] = env.data.xpos[body]
                hand[j, k, :3] = obs.ee_pose[:3]
                hand[j, k, 3] = obs.grip
        flags[j] = env.task.status.failed, env.arm.ik_misses > ref[3], env.arm.bad_rows > ref[4]
    restore(env, ref)
    assert np.isfinite(xyz).all() and np.isfinite(hand).all()
    if np.array_equal(signals[0], signals[1]):
        for x in (xyz, hand, pad, flags):
            np.testing.assert_array_equal(x[:9], x[len(NAMES):len(NAMES)+9])
    return key, tick, hashlib.sha256(ref[0].tobytes()).hexdigest(), xyz, hand, pad, flags

def episode(job):
    from praxis_sim.config import from_dict, SimConfig
    from praxis_sim.env import SimEnv
    src, out, config, spec = job
    if shutil.disk_usage(out).free < 3*1024**3:
        raise OSError("Space check")
    dest = out/src.name
    if dest.is_file():
        with np.load(dest, allow_pickle=False) as f:
            assert str(f["spec"]) == spec and str(f["source"]) == sha(src)
        return src.name, "cached"
    begin = time.monotonic()
    with np.load(src, allow_pickle=False) as f:
        tape = {k: f[k] for k in f.files}
    m = json.loads(str(tape["info"]))
    assert m["passed"] and str(tape["original_sha"]) == m["digest"]
    cfg = from_dict(SimConfig, config)
    cfg.task.name = m["task"]
    cfg.scene.assets_dir = os.environ["PRAXIS_SIM_CACHE"]
    scene = cfg.env_config()
    scene.render = False
    rows = []
    with SimEnv(scene) as env:
        env.reset(m["scene"])
        assert env.prompt == str(tape["prompt"])
        names = [n for n in m["names"] if n != "board"]
        body = [env.model.body(n).id for n in names]
        ids = identify(env, names)
        for k, (t, n, width) in enumerate(zip(tape["start"], tape["length"], tape["proposed"], strict=True)):
            pose = tape["pose"][t:t+width]
            grip = tape["grip"][t:t+width].reshape(-1)
            assert env.tick_count == t and len(grip) == len(pose) == width
            verify_frame(env, tape, t, body)
            if n > 18:
                rows.append(sweep(env, tape, t, pose, grip, body, ids, k))
            for j in range(n):
                env.step(pose[j], float(grip[j]))
                verify_frame(env, tape, t+j+1, body)
        assert len(rows) == m["eligible"] and env.tick_count == m["ticks"]
        assert bool(env.summary()["success"]) == bool(m["success"])
    names_out = ("call", "tick", "start_sha", "positions", "hand", "contacts", "flags")
    data = {n: np.stack(z) for n, z in zip(names_out, zip(*rows), strict=True)}
    with dest.with_suffix(".partial").open("xb") as f:
        np.savez_compressed(f, **data, task=m["task"], scene=m["scene"], objects=names,
             spec=spec, source=sha(src), original=m["digest"], verified=True,
             modes=GRIPS, actions=NAMES, grid=GRID, steps=SAMPLES, job=os.environ.get("SLURM_JOB_ID", "local"))
    dest.with_suffix(".partial").replace(dest)
    return src.name, len(rows), len(rows)*len(GRID), int(data["flags"].sum()), round(time.monotonic()-begin, 1)


def run(root, out, workers):
    out.mkdir(parents=True, exist_ok=True)
    path = out/"protocol.json"
    text = json.dumps(plan(), indent=2, sort_keys=True)+"\n"
    if path.exists() and path.read_text() != text:
        raise ValueError("Protocol changed")
    path.write_text(text)
    spec = sha(path)
    src = root/"runs"/"experience-tapes-v1"
    files = sorted(src.glob("*.npz"), key=lambda f: (0 if "-220" in f.name else 1, f.name))
    assert len(files) == 88
    cfg = json.loads((root/"runs"/"option-b-capture-v2"/"settings.json").read_text())["config"]
    print("Protocol", spec, len(files), len(GRID), workers, flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, row in enumerate(pool.map(episode, [(f, out, cfg, spec) for f in files])):
            print(i+1, *row, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    run(a.root, a.out, a.workers)
