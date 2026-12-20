"""Render the exterior camera for only the six permissible observations.

The model receives the current image and images from the experiments that
it chooses. Stored alternatives permit matched comparisons. No images of the
24 candidate test outcomes appear in this collection. Check the camera
renderer's physics at every recorded horizon against the headless sweep.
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
from contact_sweep import GRID, H, SAMPLES, schedule, sha
from local_branches import restore, snap
from loop_plan import SETTINGS_SHA
from software_views import prepare, simulation
import praxis_factorial as split

ARMS = ((0, 0), (1, 0), (2, 0), (3, 0), (0, 7), (0, 8))
INDEX = [GRID.index(z) for z in ARMS]
CODES = ("response_views.py", "software_views.py", "arm_branches.py", "contact_sweep.py",
         "local_branches.py", "grip_replay.py", "loop_plan.py", "praxis_factorial.py")


def spec():
    return dict(ticks=SAMPLES, probes=ARMS, code={k: sha(Path(__file__).with_name(k)) for k in CODES},
                camera="Exterior camera with the Praxis training crop, antialiased at 224 by 416.",
                note="Return to the same state between observations. Test outcomes are not rendered.",
                check="Verify sampled hand, finger and object positions against the archived CPU interventions.")


def capture(env, renderer):
    env.cameras = renderer
    try:
        return env.observe().exterior.copy()
    finally:
        env.cameras = None


def tile(rows):
    from praxis.single_arm import _tile_view, ASPECT_TOL
    raw = np.stack(rows)
    u = _tile_view(raw, 224, 416, ASPECT_TOL, antialias=True)
    values = u.permute(0, 2, 3, 1).contiguous().numpy()
    if values.shape != (len(rows), 224, 416, 3) or values.dtype != np.uint8:
        raise ValueError("Unexpected frame format")
    if any(np.ptp(row) < 25 for row in values):
        raise ValueError("Camera unavailable")
    return values


def measure(env, renderer, pose, grip, body, expected, hand, reader=tile):
    """Measure the six repeated probes. Restore the unmodified trajectory afterward."""
    ref = snap(env)
    u, v = schedule(pose, grip)
    origin = capture(env, renderer)
    images = []
    for j, (g, a) in enumerate(ARMS):
        restore(env, ref)
        for tick, command in enumerate(u[a], 1):
            obs = env.step(command, float(v[g, tick-1]))
            if tick in SAMPLES:
                index = INDEX[j], SAMPLES.index(tick)
                np.testing.assert_array_equal(env.data.xpos[body].astype("f4"), expected[index])
                np.testing.assert_array_equal(np.r_[obs.ee_pose[:3], obs.grip].astype("f4"), hand[index])
                images.append(capture(env, renderer))
    z = reader([origin]+images)
    if np.array_equal(v[0], v[1]):
        np.testing.assert_array_equal(z[1:3], z[3:5])
    restore(env, ref)
    return z


def history(env, renderer, src, archive):
    with np.load(src, allow_pickle=False) as f, np.load(archive, allow_pickle=False) as g:
        table = dict(f)
        settings = json.loads(str(f["info"]))
        assert str(g["source"]) == sha(src) and bool(g["verified"])
        names = list(g["objects"])
        hands, positions, keys = g["hand"], g["positions"], g["tick"]
    env.reset(settings["scene"])
    assert env.prompt == str(table["prompt"]) and env.task.name == settings["task"]
    bodies = [env.model.body(n).id for n in names]
    data = []
    for j, (t, n, width) in enumerate(zip(table["start"], table["length"], table["proposed"], strict=True)):
        verify_frame(env, table, t, bodies)
        z = slice(t, t+width)
        pose, grip = table["pose"][z], table["grip"][z]
        if n > 18:
            assert keys[j] == t and j == len(data)
            data.append(measure(env, renderer, pose, grip, bodies, positions[j], hands[j]))
        for k in range(n):
            env.step(pose[k], float(grip[k]))
            verify_frame(env, table, t+k+1, bodies)
    assert len(data) == settings["eligible"]
    return np.stack(data), keys


def crossed(env, renderer, src, archive):
    with np.load(src, allow_pickle=False) as f, np.load(archive, allow_pickle=False) as g:
        info = json.loads(str(f["metadata"]))
        assert info["antialias"] and env.task.name == info["task"]
        assert str(g["source"]) == sha(src) and bool(g["verified"])
        prefix, start, cmd = f["prefix"], f["initial"], f["commands"]
        camera = f["initial_camera"][:, :416].copy()
        ids, names = list(g["cells"]), list(g["objects"])
        hands, positions = g["hand"], g["positions"]
    body = [env.model.body(n).id for n in names]
    data = []
    for j in ids:
        env.reset(info["scene"])
        for row in prefix:
            env.step(row[:12], float(row[12]))
        np.testing.assert_array_equal(split.state(env), start)
        images = measure(env, renderer, cmd[j, :, :12], cmd[j, :, 12], body, positions[j], hands[j])
        np.testing.assert_array_equal(images[0], camera)
        data.append(images)
    return np.stack(data), np.array(ids)


def run(root, out, kind, groups, limits):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    path = root/"runs"/"option-b-capture-v2"/"settings.json"
    assert sha(path) == SETTINGS_SHA
    cfg = json.loads(path.read_text())["config"]
    group = "experience-" + ("cross-" if kind == "cross" else "")
    branch = root/"runs"/(group+"contact-v1")
    archive = root/"runs"/("experience-cross-v1" if kind == "cross" else "experience-tapes-v1")
    output = out/kind
    output.mkdir(exist_ok=True, parents=True)
    plan = json.dumps(spec(), sort_keys=True, indent=2)+"\n"
    target = output/"protocol.json"
    if not target.exists():
        target.write_text(plan)
    if target.read_text() != plan:
        raise ValueError("Different observation design")
    identity = sha(target)
    files = {}
    for p in sorted(branch.glob("*.npz")):
        task = p.stem.split("-")[0]
        if kind == "support":
            i = int(p.stem.split("-")[1])
            label = "pilot" if i < 2100 else "fit" if i < 2200 else "eval"
            if label not in groups:
                continue
        src = archive/p.name
        dest = output/p.name
        if dest.exists():
            with np.load(dest, allow_pickle=False) as d:
                if str(d["protocol"]) != identity or str(d["source"]) != sha(src) or str(d["response"]) != sha(p):
                    raise ValueError("Previous camera data differ")
        else:
            files.setdefault(task, []).append((src, p, dest))
    print("Pending", {k: len(v) for k, v in files.items()}, "protocol", identity, flush=True)
    end = int(os.environ["SLURM_JOB_END_TIME"])-150
    for task, items in files.items():
        with simulation(cfg, task) as env:
            renderer = env.cameras
            print("Renderer", renderer.renderer, flush=True)
            try:
                env.cameras = None
                for src, reference, dest in (items if limits is None else items[:limits]):
                    if time.time() > end or shutil.disk_usage(output).free < 9*1024**3:
                        return
                    start = time.monotonic()
                    read = crossed if kind == "cross" else history
                    images, ids = read(env, renderer, src, reference)
                    temp = dest.with_suffix("."+os.environ["SLURM_JOB_ID"]+".partial")
                    with temp.open("wb") as f:
                        np.savez_compressed(f, images=images, ids=ids, protocol=identity, source=sha(src),
                                            response=sha(reference), job=os.environ["SLURM_JOB_ID"],
                                            renderer=renderer.renderer, moves=ARMS, times=SAMPLES)
                    temp.replace(dest)
                    print(dest.name, images.shape, round(time.monotonic()-start, 2), "s",
                          round(dest.stat().st_size/1024**2, 2), "MiB", flush=True)
            finally:
                env.cameras = renderer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("kind", choices=("support", "cross"))
    parser.add_argument("--groups", nargs="+", default=("pilot", "eval", "fit"))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    threads = int(os.environ["SLURM_CPUS_PER_TASK"])
    if os.environ.get("SLURM_JOB_GPUS") or threads < 2:
        raise ValueError("Use a CPU allocation")
    with tempfile.TemporaryDirectory(prefix="px-read-", dir="/tmp") as folder:
        prepare(Path(folder), min(5, threads-1))
        run(args.root, args.out, args.kind, args.groups, args.limit)
