"""Collect camera feedback from a range of gripper commands on training tapes.

Every nonoriginal movement gets the same randomly chosen arm path for a given
decision. The isolated change is the finger sequence. The smaller test of real
interest uses a different arm shift, finger offset and timing. Every original
prefix and continuation must pass exactly. No test episode is eligible.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np

from arm_branches import verify_frame
from continuation_sensors import compress, protocol as camera_protocol
from continuation_views import observe
from local_branches import snap, restore
from partial_execution import CUT, END, H, GRID, schedule_after, sha, SETTINGS_SHA, split
from software_views import prepare, simulation

SEED = 231844
MM = (3., 9.)
SMALL = (.06, .14)
MEDIUM = (.25, .45)
TIME = (1, 3)
MODES = ("native", "arm", "low-open", "low-close", "middle-open", "middle-close",
         "open", "close", "later", "earlier")
TASKS = ("peg_in_hole_6mm", "stack_three_blocks")


def plan(out):
    original, ref = camera_protocol(out/"camera")
    info = dict(protocol=original, code=sha(__file__), seed=SEED, mm=MM, low=SMALL, middle=MEDIUM,
                time=TIME, modes=MODES, tasks=TASKS,
                split="Exactly 64 training episodes. No 2000 or 2200 layouts.",
                match="At a given state all changes use the identical altered arm path.",
                source="Retain camera features, hand poses and commands separately from reference displacements.",
                primary="Compare single exposures at several amplitudes. Use only a single result for each selected state.",
                pair="Use additional outcomes only in explicitly paired simulation controls.",
                test="The 6 mm arm, 0.10 finger and two-step timing adjustments remain out of sample.")
    path = out/"plan.json"
    text = json.dumps(info, indent=2, sort_keys=True)+"\n"
    if not path.exists():
        path.write_text(text)
    if path.read_text() != text:
        raise ValueError("Changed the training distribution")
    return sha(path), ref


def schedule(cmd, task, scene, call):
    if task not in TASKS or not 2100 <= int(scene) < 2132 or call < 0:
        raise ValueError("Only use the original 64 training recordings")
    rng = np.random.default_rng([SEED, TASKS.index(task), int(scene), int(call)])
    axis = int(rng.integers(1, 7))
    mm, low, mid, shift = (rng.choice(a) for a in (MM, SMALL, MEDIUM, TIME))
    u, grasp = schedule_after(cmd)
    arm = np.repeat(u[:1], len(MODES), axis=0)
    arm[1:, :, :3] = u[0, :, :3]+float(mm/12.)*(u[axis, :, :3]-u[0, :, :3])
    grip = np.clip(grasp[0], 0., 1.)
    g = np.repeat(grip[None], len(MODES), axis=0)
    g[:2] = grasp[0]
    for j, scale in enumerate((-low, low, -mid, mid)):
        g[j+2] = np.clip(grip+scale, 0., 1.)
    g[6] = 0.
    g[7] = 1.
    g[8] = grasp[0, np.maximum(0, np.arange(H)-shift)]
    g[9] = grasp[0, np.minimum(H-1, np.arange(H)+shift)]
    return arm, g, np.array([axis, mm, low, mid, shift])


def capture(env, renderer, ref, tape, task, read=observe, encode=compress):
    names = list(ref["objects"])
    body = [env.model.body(k).id for k in names]
    scene = int(ref["scene"])
    env.reset(scene)
    assert str(tape["prompt"]) == env.prompt
    ix = 0
    records = []
    def verify(t):
        verify_frame(env, tape, t, body)
    def forward(t):
        obs = env.step(tape["pose"][t], float(tape["grip"][t]))
        verify(t+1)
        return obs
    def sensor(obs):
        return np.r_[obs.ee_pose.astype(float), np.float64(obs.grip)]
    for k, (begin, length) in enumerate(zip(tape["start"], tape["length"], strict=True)):
        assert env.tick_count == begin
        verify(begin)
        if length < END:
            for t in range(begin, begin+length):
                forward(t)
            continue
        start = begin+CUT
        for t in range(begin, start):
            current = forward(t)
        state = snap(env)
        assert ref["call"][ix] == k and ref["tick"][ix] == start and split.digest(state[0]) == ref["initial"][ix]
        cmd = np.column_stack((tape["pose"][start:start+H], tape["grip"][start:start+H]))
        arm, grip, design = schedule(cmd, task, scene, k)
        n = len(MODES)
        signal = np.zeros((n+1, 8))
        signal[0] = sensor(current)
        views = [read(env, renderer)]
        index = [0]
        xyz = np.zeros((n+1, len(body), 3))
        xyz[0] = env.data.xpos[body]
        flags = np.zeros((n, 4), bool)
        for a in (*range(1, n), 0):
            restore(env, state)
            for j, (u, g) in enumerate(zip(arm[a], grip[a], strict=True), 1):
                obs = env.step(u, float(g))
                flags[a] |= np.array([obs.status.failed, obs.status.success, env.arm.ik_misses > state[3],
                                      env.arm.bad_rows > state[4]])
                if a == 0:
                    verify(start+j)
                    np.testing.assert_array_equal(env.data.xpos[body], ref["positions"][ix, 0, j])
            xyz[a+1] = env.data.xpos[body]
            signal[a+1] = sensor(obs)
            views.append(read(env, renderer))
            index.append(a+1)
        camera = encode(views)[np.argsort(index)]
        for a in range(2, n):
            if np.array_equal(grip[a], grip[1]):
                for field in (camera, signal, xyz):
                    np.testing.assert_array_equal(field[a+1], field[2])
        if not all(np.isfinite(x).all() for x in (camera, xyz, signal)):
            raise ValueError("Nonfinite observation")
        records.append(dict(design=design, arm=arm, grip=grip, camera=camera, sensor=signal, call=k,
                            tick=start, actual=xyz, flags=flags))
        ix += 1
        for t in range(start+H, begin+length):
            forward(t)
    assert ix == len(ref["tick"]) and ix > 0
    return {k: np.stack([r[k] for r in records]) for k in records[0]}


def run(root, out, stride, offset, limit):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    spec, base = plan(out)
    settings = root/"runs/option-b-capture-v2/settings.json"
    assert sha(settings) == SETTINGS_SHA
    cfg = json.loads(settings.read_text())["config"]
    end = int(os.environ["SLURM_JOB_END_TIME"])-210
    assert 0 <= offset < stride <= 32
    print("Training distribution", spec, "stride", stride, "offset", offset, flush=True)
    scenes = list(range(2100, 2132))[offset::stride][:limit]
    for begin in range(0, len(scenes), 8):
        for task in TASKS:
            with simulation(cfg, task) as env:
                renderer = env.cameras
                env.cameras = None
                try:
                    for scene in scenes[begin:begin+8]:
                        if time.time() > end or shutil.disk_usage(out).free < 10*1024**3:
                            return
                        start = time.monotonic()
                        stem = f"{task}-{scene}.npz"
                        source = root/"runs/experience-tapes-v1"/stem
                        path = root/"runs/experience-continuation-v1/archive"/stem
                        dest = out/stem
                        if dest.exists():
                            with np.load(dest, allow_pickle=False) as f:
                                assert str(f["protocol"]) == spec and str(f["reference"]) == sha(path)
                            continue
                        with np.load(source, allow_pickle=False) as a, np.load(path, allow_pickle=False) as b:
                            tape, ref = dict(a), dict(b)
                        assert bool(ref["verified"]) and str(ref["protocol"]) == base
                        assert str(ref["source"]) == sha(source) and int(ref["scene"]) == scene
                        info = json.loads(str(tape["info"]))
                        assert info["task"] == task and info["split"] == "train" and info["passed"]
                        np.testing.assert_array_equal(ref["actions"], GRID)
                        result = capture(env, renderer, ref, tape, task)
                        tmp = dest.with_suffix("."+os.environ["SLURM_JOB_ID"]+".partial")
                        with tmp.open("xb") as stream:
                            np.savez_compressed(stream, **result, protocol=spec, source=sha(source), reference=sha(path),
                                                job=os.environ["SLURM_JOB_ID"], renderer=renderer.renderer,
                                                task=task, scene=scene, objects=ref["objects"], modes=MODES)
                        if dest.exists():
                            raise FileExistsError(dest)
                        tmp.replace(dest)
                        print(stem, len(result["tick"]), round(time.monotonic()-start, 2), flush=True)
                finally:
                    env.cameras = renderer


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    if os.environ.get("SLURM_JOB_GPUS") or int(os.environ["SLURM_CPUS_PER_TASK"]) < 2:
        raise ValueError("Use CPU nodes with two or more cores")
    with tempfile.TemporaryDirectory(prefix="motion-feedback-", dir="/tmp") as temp:
        prepare(Path(temp), min(4, int(os.environ["SLURM_CPUS_PER_TASK"])))
        run(args.root, args.out, args.stride, args.offset, args.limit)
