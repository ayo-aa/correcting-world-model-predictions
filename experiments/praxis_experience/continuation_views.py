"""Render a verified decision and possible continuations for scientific figures.

The control path must match every stored reference tick. Camera frames after
the cut are for illustration only and remain separate from model inputs.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

from arm_branches import verify_frame
from local_branches import snap, restore
from partial_execution import CUT, END, GRID, H, freeze, schedule_after, sha, SETTINGS_SHA
from response_views import tile
from software_views import prepare, simulation


def observe(env, renderer):
    env.cameras = renderer
    try:
        obs = env.observe()
        return obs.exterior.copy(), obs.wrist.copy()
    finally:
        env.cameras = None


def simulate(env, renderer, test, data, call, i, read=observe, convert=tile):
    names = list(test["objects"])
    body = [env.model.body(k).id for k in names]
    env.reset(int(test["scene"]))
    t = int(data["start"][call])
    assert env.prompt == str(data["prompt"]) and test["tick"][i] == t+CUT
    previous = []
    verify_frame(env, data, 0, body)
    for j in range(t+CUT):
        if j-t in (0, 3):
            previous.append(read(env, renderer))
        env.step(data["pose"][j], float(data["grip"][j]))
        verify_frame(env, data, j+1, body)
    previous.append(read(env, renderer))
    ref = snap(env)
    from praxis_factorial import digest
    assert digest(ref[0]) == test["initial"][i]
    cmd = np.column_stack((data["pose"][t+CUT:t+END], data["grip"][t+CUT:t+END]))
    arm, grip = schedule_after(cmd)
    rows = list(previous)
    for k, (a, g) in enumerate(zip(arm, grip, strict=True)):
        restore(env, ref)
        for j, (u, v) in enumerate(zip(a, g, strict=True), 1):
            env.step(u, float(v))
            np.testing.assert_array_equal(env.data.xpos[body], test["positions"][i, k, j])
            assert env.task.status.failed == test["events"][i, k, j, 0]
            if k == 0:
                verify_frame(env, data, t+CUT+j, body)
            if j in (6, H):
                rows.append(read(env, renderer))
    views = np.concatenate([convert(images) for images in zip(*rows, strict=True)], axis=2)
    return dict(before=views[:3], after=views[3:].reshape(len(GRID), 2, *views.shape[1:]),
                pose=arm, finger=grip)


def load(root, task, scene, call, protocol):
    name = f"{task}-{scene}"
    src = root/"runs"/"experience-tapes-v1"/(name+".npz")
    archive = root/"runs"/"experience-continuation-v1"/"archive"/src.name
    base = root/"runs"/"option-b-capture-v2"/name/f"call_{call:03d}.npz"
    with np.load(src, allow_pickle=False) as f, np.load(archive, allow_pickle=False) as a:
        data, test = dict(f), dict(a)
    assert str(test["source"]) == sha(src) and str(test["protocol"]) == protocol
    assert bool(test["verified"]) and int(test["scene"]) == scene and str(test["task"]) == task
    idx, = np.where(test["call"] == call)[0]
    with np.load(base, allow_pickle=False) as f:
        assert int(f["seed"]) == int(data["seed"][call])
        t = int(data["start"][call])
        np.testing.assert_array_equal(f["proposed_pose"][:END], data["pose"][t:t+END])
        np.testing.assert_array_equal(f["object_xyz"][:END+1], data["object_xyz"][t:t+END+1])
        original = f["observed_canvas"][[0, 3, 9, 15, 21]]
        imagined = f["predicted_canvas"][[0, 3, 9, 15, 20]]
    return data, test, idx, str(test["source"]), sha(archive), original, imagined


def run(root, out, cases):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    setting = root/"runs"/"option-b-capture-v2"/"settings.json"
    assert sha(setting) == SETTINGS_SHA
    cfg = json.loads(setting.read_text())["config"]
    out.mkdir(exist_ok=True, parents=True)
    protocol, _ = freeze(out/"preparation")
    for case in cases:
        task, s, c = case.split("-")
        if task not in ("peg_in_hole_6mm", "stack_three_blocks"):
            raise ValueError("Missing source task")
        scene, call = int(s), int(c)
        target = out/(case+".npz")
        if target.exists():
            raise FileExistsError(target)
        if shutil.disk_usage(out).free < 10*1024**3:
            raise OSError("Check space")
        x, ref, idx, source, response, original, imagined = load(root, task, scene, call, protocol)
        with simulation(cfg, task) as env:
            renderer = env.cameras
            try:
                env.cameras = None
                images = simulate(env, renderer, ref, x, call, idx)
            finally:
                env.cameras = renderer
            video = np.concatenate([images["before"], images["after"][0]])
            drift = np.abs(video.astype(float)-original).mean(axis=(1, 2, 3))
            if np.max(drift) > 3.:
                raise ValueError("Unexpected renderer drift")
            tmp = target.with_suffix(".partial")
            with tmp.open("wb") as f:
                np.savez_compressed(f, **images, actions=GRID, original=original, imagined=imagined,
                    ticks=[0, 3, 9, 15, 21], forecasts=[0, 3, 9, 15, 20], drift=drift,
                    code=sha(__file__), original_source=source, result=response, task=task, scene=scene,
                    call=call, verified=True, renderer=renderer.renderer, job=os.environ["SLURM_JOB_ID"])
            tmp.replace(target)
            print(case, "MAE", drift, "MiB", target.stat().st_size/1024**2, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("cases", nargs="+")
    a = ap.parse_args()
    threads = int(os.environ["SLURM_CPUS_PER_TASK"])
    if os.environ.get("SLURM_JOB_GPUS") or threads < 2:
        raise ValueError("CPU allocation required")
    with tempfile.TemporaryDirectory(prefix="prefix-images-", dir="/tmp") as work:
        prepare(Path(work), min(5, threads-1))
        run(a.root, a.output, a.cases)
