"""Replay four different Praxis outputs on sixteen transfer tasks.

At calls 3 and 4 the previous physical state is fixed. Vary only the delay
of the arm, keeping pad friction and issued grip requests unchanged. For
command 0 separately test each timing correction before transmission, so
a frozen rule can pick a correction without seeing any target consequences.
The nominal trajectory is the reference for fidelity, including its mistakes.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import shutil

import numpy as np

from arm_branches import transmit
from local_branches import restore, snap
from loop_plan import NEW_TASKS, ORIGINS, SETTINGS_SHA, sha
import praxis_factorial as split

SAMPLE_HASH = "7a031e1c944fe606fa0dc8304065f138d6c486fd49eb3c52f76b168bd0cb0d6f"
DELAYS = (0, 1, 3, 5, 7)
LEADS = tuple(range(9))
H = 12
TAPS = (3, 6, 12)


def schedule(u, delay, lead):
    # Use only a known proposal. Clip at its end. Preserve the very first
    # request, then advance the remaining commands before the channel delay.
    assert u.ndim == 2 and u.shape[1] == 13 and len(u) >= H
    arm = u[np.minimum(np.arange(H) + lead, len(u)-1), :12].copy()
    arm[0] = u[0, :12]
    return np.column_stack((transmit(arm, delay), u[:H, 12]))


def env_for(config, name):
    from praxis_sim.config import SimConfig, from_dict
    from praxis_sim.env import SimEnv
    cfg = from_dict(SimConfig, config)
    cfg.scene.assets_dir = os.environ["PRAXIS_SIM_CACHE"]
    cfg.task.name = name
    opts = cfg.env_config()
    opts.render = False
    return SimEnv(opts)


def execute(env, origin, bodies, requested):
    restore(env, origin)
    xyz, hand, status = [], [], []
    for row in requested:
        observation = env.step(row[:12], float(row[12]))
        xyz.append(env.data.xpos[bodies].copy())
        hand.append(observation.ee_pose[:3].copy())
        status.append((env.task.status.success, env.task.status.failed, env.arm.ik_misses-origin[3],
                       env.arm.bad_rows-origin[4], env.task.depth(env.data) if env.task.name == "press_button" else 0.))
    return np.stack(hand), np.stack(xyz), np.asarray(status)


def save(out, **data):
    for v in data.values():
        a = np.asarray(v)
        if a.dtype.kind in "if" and not np.isfinite(a).all():
            raise ValueError("Invalid physics")
    if out.exists():
        raise FileExistsError(out)
    tmp = out.with_suffix(".partial")
    with tmp.open("wb") as fd:
        np.savez_compressed(fd, **data, delays=DELAYS, leads=LEADS, taps=TAPS)
    tmp.replace(out)
    return out.name


def support(job):
    config, path, dest = job
    with np.load(path, allow_pickle=False) as f:
        m = json.loads(str(f["info"]))
        name, scene = m["task"], m["scene"]
        n = int(f["proposed"][0])
        assert m["passed"] and m["offset"] == 0 and m["split"] == "eval" and n >= H
        assert f["original_sha"].item() == m["digest"]
        u = np.column_stack((f["pose"][:n], f["grip"][:n]))
        with env_for(config, name) as env:
            obs = env.reset(scene)
            np.testing.assert_array_equal(f["qpos"][0], env.data.qpos)
            start = obs.ee_pose[:3].copy()
            ref = snap(env)
            hand = np.stack([execute(env, ref, [0], schedule(u, d, 0))[0] for d in DELAYS])
            np.testing.assert_array_equal(hand[0].astype("f4"), f["hand"][1:H+1, :3].astype("f4"))
        return save(dest / path.name, task=name, scene=scene, start=start, commands=u[:H],
                    observed=hand[:, np.array(TAPS)-1], original=m["digest"])


def target(job):
    config, path, dest = job
    with np.load(path, allow_pickle=False) as f:
        info = json.loads(f["metadata"].item())
        name, scene, call = (info[k] for k in ("task", "scene", "call"))
        q, history, initial = f["commands"], f["prefix"], f["initial"]
        assert info["protocol"] == SAMPLE_HASH and name in NEW_TASKS
        assert len(history) == info["offset"] == initial[-1] == 21 + (call-1)*24
        assert info["initial"] == split.digest(initial)
        np.testing.assert_array_equal(f["cells"], split.CELLS)
        np.testing.assert_array_equal(q[0], q[4])
        with env_for(config, name) as env:
            for j, movement in enumerate(q):
                v, last = split.replay(env, scene, history, initial, movement)
                for key, val in v.items():
                    np.testing.assert_array_equal(f[key][j], val)
                assert split.digest(last) == f["final"][j]
            obs = env.reset(scene)
            for r in history:
                obs = env.step(r[:12], float(r[12]))
            np.testing.assert_array_equal(split.state(env), initial)
            np.testing.assert_array_equal(obs.ee_pose[:3], f["hand"][0, 0, :3])
            ref = snap(env)
            bodies = [env.model.body(k).id for k in f["objects"]]
            rows = [(j, 0) for j in range(4)] + [(0, lead) for lead in LEADS[1:]]
            values = [execute(env, ref, bodies, schedule(q[j], d, lead))
                      for d in DELAYS for j, lead in rows]
            h, xyz, status = [np.stack(v).reshape(len(DELAYS), len(rows), *v[0].shape)
                              for v in zip(*values, strict=True)]
            np.testing.assert_array_equal(h[0, :4], f["hand"][:4, 1:H+1, :3])
            np.testing.assert_array_equal(xyz[0, :4], f["positions"][:4, 1:H+1])
        return save(dest / path.name, task=name, scene=scene, call=call, cells=rows,
                    commands=q[:4], start=f["hand"][0, 0, :3], start_xyz=f["positions"][0, 0],
                    hand=h, xyz=xyz, status=status, source=sha(path), initial=info["initial"],
                    job=str(info["job"]))


def run(root, dest, workers):
    settings = root / "runs/option-b-capture-v2/settings.json"
    src = root / "runs/experience-cross-v1"
    tapes = root / "runs/experience-tapes-v1"
    assert sha(settings) == SETTINGS_SHA and sha(src / "protocol.json") == SAMPLE_HASH
    assert len(NEW_TASKS) == 16 and not set(ORIGINS).intersection(NEW_TASKS)
    if shutil.disk_usage(root).free < 3 * 1024**3:
        raise OSError("Insufficient space for transfer measurements")
    config = json.loads(settings.read_text())["config"]
    support_files = [tapes / f"{t}-{s}.npz" for t in ORIGINS for s in range(2200, 2208)]
    target_files = [src / f"{t}-{s}-{k}.npz" for t in NEW_TASKS for s in split.SEEDS for k in split.CALLS]
    assert len(target_files) == 96 and all(p.is_file() for p in support_files+target_files)
    dest.mkdir(exist_ok=False)
    for name, function, bank in (("support", support, support_files), ("target", target, target_files)):
        folder = dest / name
        folder.mkdir()
        jobs = [(config, path, folder) for path in bank]
        with ProcessPoolExecutor(workers) as pool:
            for i, label in enumerate(pool.map(function, jobs), 1):
                print(name, i, label, flush=True)
    summary = dict(source=sha(Path(__file__)), reference=SAMPLE_HASH, tasks=NEW_TASKS,
                   cases=len(target_files), delays=DELAYS, leads=LEADS, horizon=H)
    (dest / "protocol.json").write_text(json.dumps(summary, indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 3)))
    run(**vars(p.parse_args()))
