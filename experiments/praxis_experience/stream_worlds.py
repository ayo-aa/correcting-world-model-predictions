"""Collect correction and prediction trials under unseen arm calibration settings.

Previous experience consists of hand measurements during a known command.
The support bank has an H100 proposal and ten diagnostic movements, plus a
second ordinary proposal. A new task supplies seven comparison trajectories.
All comparisons begin at the same reset. A scripted controller provides only
the seed trajectory. Neither the choice of experiment nor the calibration
update receives query trajectories, object labels, or evaluation results.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation

from calibration_map import FAMILIES, HOME, UNIT, regime, transmit
from calibration_probes import POSES, free_pose, HOLD, LENGTH
from grip_replay import initial_state
from loop_plan import NEW_TASKS, ORIGINS, SETTINGS_SHA, sha

CONDITIONS = FAMILIES + ("anisotropic", "lag")
QUERY = ("nominal", "right", "left", "forward", "back", "open_yaw", "close_yaw")
SPANS = {"check": (14090, 14091), "development": tuple(range(14000, 14032)),
         "test": tuple(range(14100, 14164))}
TICKS = 24
NOISE = .7


def identity(seed, mode):
    i = SPANS[mode].index(seed)
    # Development and test share no support trajectory or target layout.
    first = 2100 if mode == "development" else (2116 if mode == "test" else 2000)
    task = ORIGINS[i % 2]
    j = (i//2) % 16
    origin = task+"-"+str(first+j)
    alt = task+"-"+str(first+((j+5) % (16 if mode != "check" else 4)))
    ix = (5*i + i//16) % 16
    return origin, alt, NEW_TASKS[ix], 15000+(seed-14000)


def distortion(seed, label, u):
    if label in FAMILIES:
        beta, radial = regime(seed, label)
        return transmit(u, beta, radial)
    if label == "lag":
        # Time dependence lies outside the static calibration model.
        beta, radial = regime(seed, "mixed")
        v = transmit(u, beta, radial)
        return v[np.maximum(np.arange(len(v))-2, 0)]
    if label != "anisotropic":
        raise ValueError("Unknown perturbation")
    # The model knows a rotation and uniform scaling. This transformation
    # stretches one direction and compresses the perpendicular direction.
    rng = np.random.default_rng([393131, seed])
    t = rng.uniform(-np.pi, np.pi)
    direction = np.array([np.cos(t), np.sin(t)])
    matrix = (2.*np.outer(direction, direction)-np.eye(2))*rng.uniform(6., 12.)
    v = np.array(u, dtype=float)
    v[:, :2] += .001*np.einsum("ij,tj->ti", matrix, (u[:, :2]-HOME)/UNIT)
    return v


def support(root, names):
    hashes, movements = [], []
    for name in names:
        src = root/"tapes"/(name+".npz")
        with np.load(src, allow_pickle=False) as f:
            assert int(f["length"][0]) >= LENGTH
            movements.append(np.column_stack([f["pose"][:LENGTH], f["grip"][:LENGTH]]))
            hashes.append(str(f["original_sha"]))
    bank = np.stack([movements[0], *(free_pose(*p) for p in POSES), movements[1]])
    assert bank.shape == (12, LENGTH, 13)
    if bank[:, :, 2].min() < .255:
        raise ValueError("The specified free-space command is too low")
    return np.concatenate([bank, np.repeat(bank[:, -1:], HOLD, axis=1)], axis=1), hashes


def alternatives(u):
    """Perturb translation or wrist angle, keeping grip and all other fields."""
    assert u.shape == (TICKS, 13)
    out = np.repeat(u[None], len(QUERY), axis=0)
    t = np.arange(TICKS)/(TICKS-1.)
    ramp = 10*t**3-15*t**4+6*t**5
    out[1, :, 1] -= .050*ramp
    out[2, :, 1] += .050*ramp
    out[3, :, 0] += .050*ramp
    out[4, :, 0] -= .050*ramp
    for j, s in ((5, 1.), (6, -1.)):
        dz = Rotation.from_euler("z", s*25.*ramp[:, None], degrees=True).as_matrix()
        p = np.einsum("tij,tjk->tik", dz, u[:, 3:12].reshape(-1, 3, 3))
        out[j, :, 3:12] = p.reshape(TICKS, 9)
    np.testing.assert_allclose(out[:, 0], np.repeat(u[:1], len(QUERY), axis=0), rtol=0., atol=1.e-12)
    return out


def target(env, scene, cfg):
    from praxis_sim import pose
    from praxis_sim.scripted import ScriptedConfig, ScriptedPick
    obs = env.reset(scene)
    control = ScriptedPick(ScriptedConfig(**cfg["policy"]["scripted"]))
    control.reset(env)
    rows = []
    while len(rows) < TICKS:
        u, grip = pose.wire_to_arrays(control.step(obs))
        if not len(u):
            raise ValueError("Empty scripted proposal")
        for p, g in zip(u, grip, strict=True):
            obs = env.step(p, float(g))
            rows.append(np.r_[p, g])
            if len(rows) == TICKS:
                break
    return alternatives(np.stack(rows).astype(float))


def collect(env, scene, moves, seed):
    start = env.reset(scene)
    signature = initial_state(env)
    def execute(u, family):
        env.reset(scene)
        np.testing.assert_array_equal(signature, initial_state(env))
        commands = distortion(seed, family, u[:, :12])
        measured = []
        for row, grip in zip(commands, u[:, 12], strict=True):
            observation = env.step(row, float(grip))
            measured.append(observation.ee_pose)
        r = env.summary()
        assert r["ticks"] == len(u)
        return np.stack(measured), [r["ik_misses"], r["bad_rows"], int(r["object_off_table"])]
    records = [execute(u, label) for label in CONDITIONS for u in moves]
    results, flags = [np.stack(k) for k in zip(*records, strict=True)]
    assert np.isfinite(results).all()
    check = execute(moves[0], "normal")
    np.testing.assert_array_equal(results[0], check[0])
    np.testing.assert_array_equal(flags[0], check[1])
    return start.ee_pose, results.reshape(len(CONDITIONS), *moves.shape[:2], 7), flags.reshape(len(CONDITIONS), len(moves), 3)


def capture(job):
    from praxis_sim.config import from_dict, SimConfig
    from praxis_sim.env import SimEnv
    root, output, cfg, mode, seed = job
    t0 = time.monotonic()
    origin, other, task, scene = identity(seed, mode)
    src, first = origin.rsplit("-", 1)
    assert src != task and int(first) != scene
    def environment(label):
        params = from_dict(SimConfig, cfg)
        params.task.name = label
        params.scene.assets_dir = os.environ["PRAXIS_SIM_CACHE"]
        spec = params.env_config()
        spec.render = False
        return SimEnv(spec)
    history, hashes = support(root, (origin, other))
    with environment(src) as e:
        initial, hand, flags = collect(e, int(first), history, seed)
    with environment(task) as e:
        requested = target(e, scene, cfg)
        now, true, checks = collect(e, scene, requested, seed)
    sensor = np.random.default_rng([354191, seed]).normal(0., NOISE, (3, LENGTH+HOLD, 2))
    out = output/f"history-{seed}.npz"
    if out.exists():
        raise FileExistsError(out)
    with out.with_suffix(".partial").open("wb") as f:
        np.savez_compressed(f, seed=seed, source=origin, ordinary=other, mode=mode, task=task,
            scene=scene, families=CONDITIONS, labels=QUERY, code=sha(__file__), hashes=hashes,
            start=initial, moves=history, hand=hand, support_flags=flags, noise=sensor,
            pose=now, query=requested, measured=true, query_flags=checks)
    out.with_suffix(".partial").replace(out)
    return seed, origin, task, int(flags.sum()), int(checks.sum()), round(time.monotonic()-t0, 2)


def main(root, output, mode, workers):
    settings = root/"settings.json"
    if sha(settings) != SETTINGS_SHA:
        raise ValueError("Changed simulator settings")
    output.mkdir(exist_ok=True, parents=True)
    cfg = json.loads(settings.read_text())["config"]
    jobs = [(root, output, cfg, mode, seed) for seed in SPANS[mode]
            if not (output/f"history-{seed}.npz").exists()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(capture, jobs):
            print(*row, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--mode", choices=SPANS, default="check")
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    main(a.root, a.out, a.mode, a.workers)
