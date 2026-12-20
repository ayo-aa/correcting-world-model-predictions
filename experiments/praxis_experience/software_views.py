"""Qualify CPU-only two-camera rendering for closed-loop Praxis experiments."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np


def prepare(cache: Path, threads: int = 4):
    """Restrict EGL to Mesa software rendering before importing MuJoCo."""
    if "mujoco" in sys.modules or threads < 1:
        raise RuntimeError("Configure the software renderer before loading MuJoCo")
    vendor = next((p for d in ("/usr/share", "/etc", "/usr/local/share")
                   for p in sorted(Path(d, "glvnd/egl_vendor.d").glob("*mesa*.json"))), None)
    if vendor is None:
        raise RuntimeError("Mesa EGL vendor file missing")
    os.environ.update(MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", CUDA_VISIBLE_DEVICES="",
                      LIBGL_ALWAYS_SOFTWARE="1", MESA_LOADER_DRIVER_OVERRIDE="swrast",
                      GALLIUM_DRIVER="llvmpipe", MESA_SHADER_CACHE_DIR=str(cache),
                      LP_NUM_THREADS=str(threads), __EGL_VENDOR_LIBRARY_FILENAMES=str(vendor),
                      EGL_PLATFORM="surfaceless", MUJOCO_EGL_DEVICE_ID="0")


def simulation(cfg, task):
    from praxis_sim.config import SimConfig, from_dict
    from praxis_sim.env import SimEnv
    from praxis_sim.gl import is_software_renderer

    config = from_dict(SimConfig, cfg)
    config.task.name = task
    config.scene.assets_dir = os.environ["PRAXIS_SIM_CACHE"]
    spec = config.env_config()
    spec.render = True
    spec.render_overview = False
    spec.scene.overview_width = spec.scene.overview_height = 0
    env = SimEnv(spec)
    if not is_software_renderer(env.cameras.renderer):
        name = env.cameras.renderer
        env.close()
        raise RuntimeError(f"Expected a CPU renderer, got {name}")
    return env


def validate(root, cache, out):
    prepare(cache)
    archive = root / "runs/option-b-capture-v2"
    cfg = json.loads((archive / "settings.json").read_text())["config"]
    out.mkdir(exist_ok=False)
    for task in ("peg_in_hole_6mm", "stack_three_blocks"):
        with simulation(cfg, task) as env:
            name = task + "-2000"
            print(name, env.cameras.renderer, flush=True)
            with np.load(archive / name / "call_000.npz", allow_pickle=False) as f:
                u, g = f["proposed_pose"], f["proposed_grip"]
                truth = f["observed_canvas"]
                q, v = f["qpos"], f["qvel"]
                pose = f["observed_pose"]
            observations = []
            t0 = time.monotonic()
            for i in range(len(u) + 1):
                obs = env.reset(2000) if i == 0 else env.step(u[i-1], float(g[i-1]))
                np.testing.assert_array_equal(env.data.qpos, q[i])
                np.testing.assert_array_equal(env.data.qvel, v[i])
                np.testing.assert_array_equal(obs.ee_pose, pose[i])
                observations.append(obs)
            duration = time.monotonic() - t0
            print(len(observations), "verified states, seconds", duration, flush=True)
            from praxis import single_arm
            x = np.stack([r.exterior for r in observations])
            w = np.stack([r.wrist for r in observations])
            tiles = []
            for aa in (True, False):
                z = single_arm.tile_clip(x, w, 224, 416, antialias=aa)
                tiles.append(z[0].permute(1, 2, 3, 0).byte().contiguous().numpy())
            delta = np.abs(np.array(tiles, dtype=np.float32)-truth[None])
            for i, aa in enumerate((True, False)):
                for cam, d in zip(("outside", "wrist"), np.split(delta[i], 2, axis=2), strict=True):
                    print(name, aa, cam, "MAE p95 >10 fraction", float(d.mean()),
                          float(np.quantile(d, .95)), float((d > 10).mean()), flush=True)
            index = np.array([0, 10, 21])
            np.savez_compressed(out / (name+".npz"), task=task, ticks=index, reference=truth[index],
                                antialias=tiles[0][index], plain=tiles[1][index], seconds=duration,
                                renderer=env.cameras.renderer, mae=delta.mean((2, 3, 4)),
                                p95=np.quantile(delta, .95, axis=(2, 3, 4)), count=len(truth))


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("root", type=Path)
    a = args.parse_args()
    with tempfile.TemporaryDirectory(prefix="praxis-software-", dir="/tmp") as tmp:
        validate(a.root, Path(tmp), a.root / "runs" / ("experience-software-"+os.environ["SLURM_JOB_ID"]))
