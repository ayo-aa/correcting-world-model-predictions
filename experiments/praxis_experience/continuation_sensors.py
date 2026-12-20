"""Collect the camera and hand readings after a single possible interaction.

One pass through each training tape supplies the sensor for every continuation.
Only the training code chooses which one of those readings reaches the learner.
The simulator's exact object coordinates are used only for replay verification.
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
from color_evidence import describe, FIELDS, PROFILES
from continuation_views import observe
from local_branches import snap, restore
from partial_execution import CUT, END, GRID, H, freeze, schedule_after, sha, SETTINGS_SHA, split
from response_views import tile
from software_views import prepare, simulation

CODES = ("continuation_sensors.py", "color_evidence.py", "continuation_views.py",
         "response_views.py", "software_views.py")


def protocol(folder):
    folder.mkdir(parents=True, exist_ok=True)
    reference, _ = freeze(folder/"reference")
    spec = dict(source=reference, code={k: sha(Path(__file__).with_name(k)) for k in CODES},
                fields=FIELDS, profiles=PROFILES, steps=[CUT, END], actions=GRID,
                measurement="Use measured hand pose, finger reading and image features at both boundaries.",
                cameras="Exterior and wrist. Use the same antialiased 224 by 416 crop as the original tape.",
                scope="Source tasks. Allow supervision from a single selected action per training decision.",
                verification="Check exact object positions on every action. Check every original state.")
    text = json.dumps(spec, indent=2, sort_keys=True)+"\n"
    path = folder/"sensors.json"
    if not path.exists():
        path.write_text(text)
    if path.read_text() != text:
        raise ValueError("Different sensors")
    return sha(path), reference


def compress(images):
    views = np.concatenate([tile(rows) for rows in zip(*images, strict=True)], axis=2)
    return np.stack([describe(v) for v in views])


def capture(env, renderer, ref, tape, read=observe, encode=compress):
    names = list(ref["objects"])
    bodies = [env.model.body(name).id for name in names]
    env.reset(int(ref["scene"]))
    assert env.prompt == str(tape["prompt"])
    ix = 0
    records = []
    def advance(t):
        result = env.step(tape["pose"][t], float(tape["grip"][t]))
        verify_frame(env, tape, t+1, bodies)
        return result
    def reading(obs):
        return np.r_[np.asarray(obs.ee_pose, dtype=np.float64), np.float64(obs.grip)]
    for k, (start, length) in enumerate(zip(tape["start"], tape["length"], strict=True)):
        assert env.tick_count == start
        verify_frame(env, tape, start, bodies)
        if length < END:
            for j in range(start, start+length):
                advance(j)
            continue
        stop = start+CUT
        for j in range(start, stop):
            current = advance(j)
        snapshot = snap(env)
        assert split.digest(snapshot[0]) == ref["initial"][ix]
        assert int(ref["call"][ix]) == k and int(ref["tick"][ix]) == stop
        cmd = np.column_stack((tape["pose"][stop:stop+H], tape["grip"][stop:stop+H]))
        arm, grip = schedule_after(cmd)
        sensors = np.zeros((1+len(GRID), 8))
        sensors[0] = reading(current)
        images = [read(env, renderer)]
        index = [0]
        for a in (*range(1, len(GRID)), 0):
            restore(env, snapshot)
            for t, (pose, g) in enumerate(zip(arm[a], grip[a], strict=True), 1):
                last = env.step(pose, float(g))
                np.testing.assert_array_equal(env.data.xpos[bodies], ref["positions"][ix, a, t])
                assert last.status.failed == ref["events"][ix, a, t, 0]
                if a == 0:
                    verify_frame(env, tape, stop+t, bodies)
            sensors[1+a] = reading(last)
            np.testing.assert_array_equal(sensors[1+a, [0, 1, 2, 7]], ref["outcome"][ix, a, -1])
            index.append(1+a)
            images.append(read(env, renderer))
        tracks = encode(images)[np.argsort(index)]
        if np.array_equal(grip[1], grip[7]):
            np.testing.assert_array_equal(tracks[2:8], tracks[8:14])
            np.testing.assert_array_equal(sensors[2:8], sensors[8:14])
        records.append(dict(camera=tracks, sensor=sensors, call=k, tick=stop))
        ix += 1
        for j in range(start+END, start+length):
            advance(j)
    assert ix == len(ref["tick"]) and ix > 0
    return {k: np.stack([row[k] for row in records]) for k in records[0]}


def run(root, dest, groups, stride, offset, limit):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    settings = root/"runs"/"option-b-capture-v2"/"settings.json"
    assert sha(settings) == SETTINGS_SHA
    cfg = json.loads(settings.read_text())["config"]
    spec, template = protocol(dest)
    path = root/"runs"/"experience-continuation-v1"/"archive"
    source = root/"runs"/"experience-tapes-v1"
    files = sorted(path.glob("*.npz"))
    assert len(files) == 88 and 0 <= offset < stride
    batches = {}
    for f in files[offset::stride]:
        tag, scene = f.stem.split("-")
        group = "pilot" if int(scene) < 2100 else "train" if int(scene) < 2200 else "eval"
        if group not in groups:
            continue
        if (dest/f.name).is_file():
            with np.load(dest/f.name, allow_pickle=False) as r:
                assert str(r["protocol"]) == spec and str(r["reference"]) == sha(f)
            continue
        batches.setdefault(tag, []).append(f)
    print("Sensor protocol", spec, {k: len(v) for k, v in batches.items()}, flush=True)
    end = int(os.environ["SLURM_JOB_END_TIME"])-290
    for task, files in batches.items():
        with simulation(cfg, task) as env:
            renderer = env.cameras
            print("Renderer", renderer.renderer, flush=True)
            try:
                env.cameras = None
                for f in files[:limit]:
                    if time.time() > end or shutil.disk_usage(dest).free < 10*1024**3:
                        return
                    begin = time.monotonic()
                    src = source/f.name
                    with np.load(f, allow_pickle=False) as b, np.load(src, allow_pickle=False) as r:
                        ref, tape = dict(b), dict(r)
                    assert bool(ref["verified"]) and str(ref["protocol"]) == template
                    assert str(ref["source"]) == sha(src)
                    info = json.loads(str(tape["info"]))
                    assert info["passed"] and info["split"] in groups and info["task"] == task
                    np.testing.assert_array_equal(ref["actions"], GRID)
                    data = capture(env, renderer, ref, tape)
                    out = dest/f.name
                    tmp = out.with_suffix("."+os.environ["SLURM_JOB_ID"]+".partial")
                    with tmp.open("xb") as stream:
                        np.savez_compressed(stream, **data, protocol=spec, reference=sha(f), source=sha(src),
                                            renderer=renderer.renderer, job=os.environ["SLURM_JOB_ID"],
                                            task=task, scene=info["scene"], actions=GRID)
                    if out.exists():
                        raise FileExistsError(out)
                    tmp.replace(out)
                    print(out.name, data["camera"].shape, round(time.monotonic()-begin, 2), flush=True)
            finally:
                env.cameras = renderer


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--groups", nargs="+", choices=["pilot", "train", "eval"], default=["pilot", "train"])
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    if os.environ.get("SLURM_JOB_GPUS") or int(os.environ["SLURM_CPUS_PER_TASK"]) < 2:
        raise ValueError("Use a CPU allocation with at least two cores")
    with tempfile.TemporaryDirectory(prefix="sensor-tracks-", dir="/tmp") as cache:
        prepare(Path(cache), min(4, int(os.environ["SLURM_CPUS_PER_TASK"])))
        run(a.root, a.dest, a.groups, a.stride, a.offset, a.limit)
