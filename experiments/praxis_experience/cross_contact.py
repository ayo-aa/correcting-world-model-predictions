"""Test grip and arm changes at the same histories as the native sampling experiment.

The four distinct proposals are blocks of one trial. All branches start from
the original state at the policy call, so only cell zero advances history.
The replay checks all five original samples, including the repeated draw.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import shutil

import numpy as np

from contact_sweep import GRID, GRIPS, H, NAMES, SAMPLES, identify, plan, sha, sweep
from cpu_factorial import filename, freeze as sampling_plan, split
from loop_plan import SETTINGS_SHA

PROPOSALS = (0, 1, 2, 3)
READ = ("positions", "grip", "pinch", "ik", "bad_row", "success", "failed", "button_depth")
FIELDS = ("initial", "prefix", "commands", "objects", "hand", "final", "cells") + READ


def design(out):
    out.mkdir(exist_ok=True, parents=True)
    spec = dict(sampling=sampling_plan(out/"generation"), sweep=plan(), proposals=PROPOSALS,
                alignment="Each branch starts at the same verified state before the first command.",
                held="Sixteen tasks outside peg insertion and stacking. Three scenes per task.",
                control="Replicate all five trajectories and check the original 0.4 and 0.8 second outcomes.",
                unit="Mean over four proposals and two calls per scene, then scenes and tasks.",
                flags="Track simulated failure, IK misses and invalid commands. Keep all outcomes.",
                code=sha(Path(__file__)))
    path = out/"protocol.json"
    content = json.dumps(spec, indent=2, sort_keys=True)+"\n"
    if not path.exists():
        path.write_text(content)
    if path.read_text() != content:
        raise ValueError("Experiment design changed")
    return sha(path), spec["sampling"]


def replay_all(env, seed, rows):
    commands = rows["commands"]
    initial = rows["initial"]
    prefix = rows["prefix"]
    assert commands.shape == (5, 24, 13)
    assert len(prefix) == initial[-1] and len(prefix) in (69, 93)
    np.testing.assert_array_equal(rows["cells"], split.CELLS)
    for cell, req in enumerate(commands):
        values, final = split.replay(env, seed, prefix, initial, req)
        for field in READ:
            np.testing.assert_array_equal(values[field], rows[field][cell])
        if split.digest(final) != rows["final"][cell]:
            raise ValueError("Original proposal could not be reproduced")

    names = split.names_for(env)
    np.testing.assert_array_equal(rows["objects"], names)
    body = [env.model.body(n).id for n in names]
    lookup = identify(env, names)
    assert len(lookup[0]) == 4 and len(lookup[1]) == len(body)
    outputs = []
    for cell in PROPOSALS:
        # Reset all derived contact and geometry buffers, including the state
        # measured at tick zero. mj_setState alone would leave these stale.
        env.reset(seed)
        for row in prefix:
            env.step(row[:12], float(row[12]))
        np.testing.assert_array_equal(split.state(env), initial)
        np.testing.assert_array_equal(env.data.xpos[body], rows["positions"][cell, 0])
        req = commands[cell]
        result = sweep(env, None, len(prefix), req[:, :12], req[:, 12], body, lookup, cell, audit=False)
        _, _, _, xyz, hand, pad, flags = result
        np.testing.assert_array_equal(xyz[0], rows["positions"][cell, list(SAMPLES)].astype(np.float32))
        ref = np.column_stack((rows["hand"][cell, :, :3], rows["grip"][cell]))
        np.testing.assert_array_equal(hand[0], ref[list(SAMPLES)].astype(np.float32))
        assert hand.shape == (len(GRID), len(SAMPLES), 4)
        assert pad.shape == (len(GRID), H+1, len(names))
        outputs.append((xyz, hand, pad, flags))
    fields = ("positions", "hand", "contacts", "flags")
    out = {f: np.stack(v) for f, v in zip(fields, zip(*outputs), strict=True)}
    start = out["contacts"][:, :, 0]
    np.testing.assert_array_equal(start, np.broadcast_to(start[0, 0], start.shape))
    return out


def episode(args):
    from praxis_sim.config import SimConfig, from_dict
    from praxis_sim.env import SimEnv
    cfg, source, dest, digest, sampling = args
    identity = sha(source)
    if dest.is_file():
        with np.load(dest, allow_pickle=False) as f:
            assert str(f["source"]) == identity and str(f["protocol"]) == digest
        return source.name, "verified cache"
    if shutil.disk_usage(dest.parent).free < 3*1024**3:
        raise OSError("Insufficient free space")
    with np.load(source, allow_pickle=False) as f:
        r = {k: f[k] for k in FIELDS}
        info = json.loads(str(f["metadata"]))
    task, seed, call = [info[k] for k in ("task", "scene", "call")]
    assert task in split.task_order() and seed in split.SEEDS and call in split.CALLS
    assert info["protocol"] == sampling and info["initial"] == split.digest(r["initial"])
    assert info["offset"] == 21+24*(call-1) == len(r["prefix"])
    assert source.name == filename(task, seed, call)
    config = from_dict(SimConfig, cfg)
    config.scene.assets_dir = os.environ["PRAXIS_SIM_CACHE"]
    config.task.name = task
    scene = config.env_config()
    scene.render = False
    with SimEnv(scene) as env:
        data = replay_all(env, seed, r)
        assert env.prompt == info["prompt"]
    tmp = dest.with_suffix("."+os.environ.get("SLURM_JOB_ID", "local")+".partial")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **data, modes=GRIPS, actions=NAMES, grid=GRID, steps=SAMPLES, cells=PROPOSALS,
                objects=r["objects"], task=task, scene=seed, call=call, protocol=digest, source=identity,
                reference=info["initial"], verified=True, job=os.environ.get("SLURM_JOB_ID", "local"))
    tmp.replace(dest)
    return source.name, len(GRID)*len(PROPOSALS), data["flags"].sum(axis=(0, 1)).tolist()


def run(path, source, dest, workers):
    if sha(path) != SETTINGS_SHA:
        raise ValueError("Wrong simulator configuration")
    if os.environ.get("SLURM_JOB_GPUS") or workers > int(os.environ.get("SLURM_CPUS_PER_TASK", workers)):
        raise ValueError("Check CPU allocation")
    cfg = json.loads(path.read_text())["config"]
    digest, sampling = design(dest)
    names = sorted(source.glob("*.npz"))
    if not names:
        raise ValueError("No completed calls")
    jobs = [(cfg, x, dest/x.name, digest, sampling) for x in names]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for j, row in enumerate(pool.map(episode, jobs)):
            print(j+1, *row, flush=True)
    print("Verified", len(jobs), "calls", digest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("settings", "source", "output"):
        p.add_argument(field, type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    run(args.settings, args.source, args.output, args.workers)
