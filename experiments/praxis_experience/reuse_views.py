"""Render generated paths for inspection after the independent physics check."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
import numpy as np

from local_branches import snap, restore
import praxis_factorial as native
from retarget_sim import SETTINGS, sha
from software_views import prepare, simulation

LABELS = ("repeat", "prior", "learned", "measured-gate")
TIMES = (3, 9, 15)


def capture(env, renderer):
    env.cameras = renderer
    try:
        obs = env.observe()
        return obs.exterior.copy(), obs.wrist.copy()
    finally:
        env.cameras = None


def compare(env, renderer, data, plan, replay, methods):
    from praxis.single_arm import tile_clip
    eq = np.testing.assert_array_equal
    meta = json.loads(str(data["metadata"]))
    env.reset(meta["scene"])
    if env.prompt != meta["prompt"] or not meta["antialias"]:
        raise ValueError("Unexpected camera or instruction")
    for u in data["prefix"]:
        env.step(u[:12], float(u[12]))
    start = snap(env)
    eq(native.state(env), data["initial"])
    eq(native.names_for(env), data["objects"])
    eq(plan["methods"], replay["methods"])
    eq(plan["pair"], replay["pair"])
    index = [list(plan["methods"]).index(m) for m in methods]
    ids = [env.model.body(name).id for name in data["objects"]]

    def tile(frames):
        a, b = [np.stack(v) for v in zip(*frames, strict=True)]
        rows = tile_clip(a, b, 224, 416, antialias=True)
        return rows[0].permute(1, 2, 3, 0).byte().contiguous().numpy()

    eq(tile([capture(env, renderer)])[0], data["initial_camera"])
    times = [list(data["readings"]).index(t) for t in TIMES]
    groups = []
    for i, (cell, _) in enumerate(plan["pair"][:2]):
        frames = []
        for j in index:
            restore(env, start)
            moments = []
            for k, u in enumerate(plan["paths"][i, j]):
                env.step(u[:12], float(u[12]))
                eq(env.data.xpos[ids], replay["positions"][i, j, k])
                eq(env.arm.pinch(), replay["pinch"][i, j, k])
                eq(env.arm.grip(), replay["grip"][i, j, k])
                eq(env.task.status.failed, replay["failed"][i, j, k])
                eq(env.task.status.success, replay["success"][i, j, k])
                if k + 1 in TIMES:
                    moments.append(capture(env, renderer))
            images = tile(moments)
            if plan["methods"][j] == "repeat":
                eq(images, data["observed"][cell, times])
            frames.append(images)
        groups.append(frames)
    return np.stack(groups)


def run(root, plans, outcomes, output, cases):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    settings = root/"runs/option-b-capture-v2/settings.json"
    if sha(settings) != SETTINGS or os.environ.get("SLURM_JOB_GPUS"):
        raise ValueError("Require the original simulator settings and a CPU node")
    cfg = json.loads(settings.read_text())["config"]
    output.mkdir(parents=True, exist_ok=True)
    paths = sorted(plans.glob("*.npz"))
    if cases:
        paths = [p for p in paths if p.stem in cases]
        if len(paths) != len(set(cases)):
            raise ValueError("Unrecognized replay")
    if not paths:
        raise ValueError("No commands supplied")
    for path in paths:
        original = root/"runs/experience-cross-v1"/path.name
        result = outcomes/path.name
        destination = output/path.name
        if destination.exists() or shutil.disk_usage(output).free < 3 * 1024**3:
            raise OSError("Check output folder")
        with np.load(original, allow_pickle=False) as f, np.load(path, allow_pickle=False) as p:
            data, plan = dict(f), dict(p)
        with np.load(result, allow_pickle=False) as f:
            replay = dict(f)
        hashes = dict(source=sha(original), requested=sha(path), simulation=sha(result))
        if (not bool(replay["verified"]) or str(replay["script"]) != sha(Path(__file__).with_name("retarget_sim.py"))
                or str(plan["spec"]) != sha(plans/"protocol.json") or str(plan["spec"]) != str(replay["spec"])
                or str(plan["source"]) != hashes["source"]
                or any(str(replay[k]) != hashes[k] for k in ("source", "requested"))):
            raise ValueError("Simulation and plan hashes differ")
        meta = json.loads(str(data["metadata"]))
        with simulation(cfg, meta["task"]) as env:
            renderer = env.cameras
            env.cameras = None
            try:
                frames = compare(env, renderer, data, plan, replay, LABELS)
            finally:
                env.cameras = renderer
        tmp = destination.with_suffix(".partial")
        with tmp.open("xb") as stream:
            np.savez_compressed(stream, **hashes, frames=frames, times=TIMES, methods=LABELS,
                                job=os.environ.get("SLURM_JOB_ID", "local"), script=sha(__file__))
        tmp.replace(destination)
        print(path.name, frames.shape, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "plans", "outcomes", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("cases", nargs="*")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as cache:
        prepare(Path(cache), min(4, int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))))
        run(**vars(args))
