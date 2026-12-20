"""Run the frozen Praxis policy in a CPU-rendered simulator with fresh observations.

Each arm starts at the identical initial state with a fresh policy session.
A shared first proposal is valid only for identical images, pose, prompt and
noise. Subsequent calls see their own observations. To resume a partial trial,
replay the stored raw decisions and re-encode the verified camera history.
Save raw proposals separately from corrected commands and actuator inputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np

import cpu_praxis as cpu
from loop_plan import (PRIMARY, COMPARISONS, RETAIN, SETTINGS_SHA, bank, conditions,
                       freeze, sha, sources, trials, NEW_TASKS, ORIGINS)
from software_views import prepare, simulation


def array_hash(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        z = np.asarray(a)
        h.update(str((z.shape, z.dtype)).encode())
        h.update(z.tobytes())
    return h.hexdigest()


def observation_hash(obs, prompt, seed):
    return array_hash(prompt, seed, *(obs[k] for k in sorted(obs)))


def atomic(path, **kw):
    tmp = path.with_suffix("."+os.environ.get("SLURM_JOB_ID", "test")+".partial")
    with tmp.open("xb") as f:
        np.savez_compressed(f, **kw)
    tmp.replace(path)


def frame(o):
    side = [np.asarray(x) for x in (o.exterior, o.wrist)]
    if any(x.shape != (288, 512, 3) or x.dtype != np.uint8 for x in side):
        raise ValueError("Invalid camera frame")
    return np.concatenate([x[::2, ::2] for x in side], axis=1)


def initial_hash(env):
    import mujoco
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    arr = np.empty(mujoco.mj_stateSize(env.model, spec))
    mujoco.mj_getState(env.model, env.data, arr, spec)
    return array_hash(arr, env.arm.q_cmd, env.arm.grip_cmd)


def remembered(path, info):
    if not path.exists():
        return []
    with np.load(path, allow_pickle=False) as f:
        if str(f["metadata"]) != info:
            raise ValueError(f"Run metadata changed for {path}")
        n = len(f["inputs"])
        return [(str(f["inputs"][j]), f["latent"][j], str(f["checks"][j]))
                for j in range(n)]


def policy_call(session, obs, seed, memo=None):
    """Invoke native step or replay its stored action tensor with the same input."""
    import torch
    from praxis import single_arm
    fingerprint = observation_hash(obs, session.state.prompt, seed)
    if memo is None:
        result = session.step(obs)
        if result.seed != seed:
            raise ValueError("Changed sampler noise")
        latent = result.pred_action_norm.float().cpu().numpy().copy()
        wire = result.commands
        depth = result.depth
    else:
        stamp, latent, _ = memo
        if stamp != fingerprint:
            raise ValueError("The previous call observed a different world")
        x = session.state.prepare(obs, None)
        depth = x.depth
        assert session.seed+x.chunk_index == seed and x.prompt == single_arm.text_encoder_prompt(session.state.prompt)
        wire = session.state.finish(x, torch.from_numpy(latent))
    p, g = single_arm.wire_to_arrays(wire)
    if len(p) != (24 if depth else 21) or not np.isfinite(latent).all():
        raise ValueError("Invalid CPU sample")
    u = np.column_stack([p, g])
    if u.shape != (len(p), 13) or not np.isfinite(u).all():
        raise ValueError("Invalid proposed commands")
    return fingerprint, latent, u, int(depth)


def episode(root, protocol, out, pipe, sim, case, controller, actuator, label, end):
    from praxis.sim.loop import FrameCheck, History
    begin = time.monotonic()
    dst = out / case.file(label)
    checkpoint = out / "state" / dst.name
    first = out / "state" / f"first-{case.number:03d}.npz"
    obs = sim.reset(case.scene)
    obs0 = initial_hash(sim)
    session = pipe.session(prompt=sim.prompt, seed=case.seed, control_mode="droid_impedance",
                           max_context_chunks=1, exec_horizon=24, skip_last_video=True)
    session.overlap_expert = session.pair_cfg = False
    hist, check = History(), FrameCheck()
    hist.push(obs)
    check(obs)
    settings = dict(time_limit=sim.max_ticks, prompt=sim.prompt, renderer=sim.cameras.renderer,
                    task=case.task, scene=case.scene, index=case.index, seed=case.seed, number=case.number,
                    method=label, condition=case.family, group=case.scope, calibration_origin=case.origin,
                    initial=obs0, protocol=protocol, software=sources(), antialias=bool(session.state.antialias))
    info = json.dumps(settings, sort_keys=True, allow_nan=False)
    if dst.exists():
        with np.load(dst, allow_pickle=False) as f:
            if str(f["metadata"]) != info or not bool(f["finished"]):
                raise ValueError("Result conflict")
        return True
    prefix = remembered(checkpoint, info)
    saved = remembered(first, protocol) if case.scope != "qualify" else []
    if len(saved) > 1:
        raise ValueError("Corrupt first proposal")
    history = [(obs.ee_pose, obs.grip)]
    inputs, latents, checks, proposed, target, physical = [], [], [], [], [], []
    frames, times, steps, jobs = [], [], [], []
    positions, velocities = [sim.data.qpos.copy()], [sim.data.qvel.copy()]
    start, hit, done = 0, None, False
    while not done:
        if time.time() > end-170. or shutil.disk_usage(root).free < 8*1024**3:
            cpu.log("Reached run limit", dst.name, "after", len(inputs), "calls")
            return False
        t = time.monotonic()
        k = len(inputs)
        fallback = prefix[k] if k < len(prefix) else (saved[0] if not k and saved else None)
        raw = hist.obs_dict()
        frames.append(frame(hist.latest))
        fingerprint, latent, u, depth = policy_call(session, raw, case.seed+k, fallback)
        assert depth == min(k, 1) and session.state.chunk_index == k+1
        t1 = time.monotonic()
        if k == 0 and not first.exists() and case.scope != "qualify":
            atomic(first, metadata=protocol, inputs=[fingerprint], latent=[latent], checks=[""])
        # Give the correction only the native proposal and the estimate from previous tasks.
        v = controller.apply(u[:, :12])
        w = actuator.apply(v)
        np.testing.assert_array_equal(v[:, 2:], u[:, 2:12])
        np.testing.assert_array_equal(w[:, 2:], u[:, 2:12])
        n = 0
        for pose, grip in zip(w, u[:, 12], strict=True):
            obs = sim.step(pose, float(grip))
            check(obs)
            hist.push(obs)
            history.append((obs.ee_pose, obs.grip))
            positions.append(sim.data.qpos.copy())
            velocities.append(sim.data.qvel.copy())
            n += 1
            if obs.tick != start+n:
                raise ValueError("Simulator skipped a step")
            if obs.status.success and hit is None:
                hit = obs.tick
            if obs.tick >= sim.max_ticks or (hit is not None and obs.tick >= hit+15):
                done = True
                break
        if check.bad_ticks:
            raise ValueError("Failed camera check")
        stamp = array_hash(u, v, w, positions[-1], velocities[-1], obs.ee_pose, obs.grip, n)
        if k < len(prefix) and stamp != prefix[k][2]:
            raise ValueError("Partial trial failed physical replay")
        inputs.append(fingerprint)
        latents.append(latent)
        checks.append(stamp)
        proposed.append(u[:n])
        target.append(v[:n])
        physical.append(w[:n])
        steps.append((start, n, depth, case.seed+k))
        start += n
        jobs.append(os.environ["SLURM_JOB_ID"])
        times.append((t1-t, time.monotonic()-t1, int(fallback is not None)))
        if not done:
            atomic(checkpoint, metadata=info, inputs=inputs, latent=latents, checks=checks)
        cpu.log(dst.stem, "call", k, "tick", start, "of", sim.max_ticks, "hit", hit,
                "compute", round(times[-1][0], 2), "step", round(times[-1][1], 2),
                "replayed", bool(times[-1][2]))
    frames.append(frame(hist.latest))
    r = sim.summary()
    assert start == r["ticks"] == obs.tick and bool(r["success"]) == (hit is not None)
    assert len(inputs) >= len(prefix)
    assert len(history) == len(positions) == start+1
    assert not r["bad_rows"]
    if dst.exists():
        raise FileExistsError(dst)
    atomic(dst, metadata=info, finished=True, summary=json.dumps(r, allow_nan=False),
           inputs=inputs, latent=latents, checks=checks, steps=steps, timing=times, jobs=jobs,
           poses=np.concatenate(proposed), corrected=np.concatenate(target),
           actual=np.concatenate(physical), hand=np.stack([p for p, _ in history]),
           grip=np.asarray([g for _, g in history]), qpos=positions, qvel=velocities, images=frames,
           estimate=controller.parameters, probes=controller.probes, hidden=actuator.parameters)
    if checkpoint.is_file():
        checkpoint.unlink()
    cpu.log("Completed", dst.name, "seconds", round(time.monotonic()-begin, 2))
    return True


def run(root, source, out, ids, methods, end):
    if os.environ.get("SLURM_JOB_GPUS"):
        raise ValueError("CPU jobs only")
    if shutil.disk_usage(root).free < 12*1024**3 or shutil.disk_usage("/tmp").free < 2*1024**3:
        raise OSError("Insufficient free space")
    plan = trials()
    if len(set(ids)) != len(ids) or len(set(methods)) != len(methods):
        raise ValueError("Repeated trial")
    out.mkdir(parents=True, exist_ok=True)
    (out / "state").mkdir(exist_ok=True)
    protocol = freeze(out)
    cfgpath = root / "runs/option-b-capture-v2/settings.json"
    if sha(cfgpath) != SETTINGS_SHA:
        raise ValueError("Model or simulator settings changed")
    cfg = json.loads(cfgpath.read_text())["config"]
    controller_bank = bank(source)
    todo = [(plan[i], lab) for i in ids for lab in methods if not (out / plan[i].file(lab)).exists()]
    if not todo:
        cpu.log("All requested runs already exist")
        return
    cpu.log("Protocol", protocol, "inputs", sources(), "episodes", len(todo))
    with tempfile.TemporaryDirectory(prefix="praxis-loop-", dir="/tmp") as cache:
        os.environ["TORCH_COMPILE_DISABLE"] = "1"
        prepare(Path(cache), threads=4)
        cpu.configure(Path(cache), int(os.environ["SLURM_CPUS_PER_TASK"]))
        import torch
        from praxis_sim.eval_suites import DROID_TASKS, HARD_TASKS
        assert set(DROID_TASKS + HARD_TASKS) == set(ORIGINS + NEW_TASKS)
        cpu.validate()
        with torch.inference_mode(), cpu.reference(pretiled=False):
            pipe = cpu.load(root, cfg)
            for case, label in todo:
                correction, actuator = conditions(controller_bank, case, label)
                if time.time() > end-360:
                    return
                with simulation(cfg, case.task) as sim:
                    cpu.log("Starting", case.file(label), sim.cameras.renderer)
                    if not episode(root, protocol, out, pipe, sim, case, correction, actuator, label, end):
                        return
            cpu.log("Finished", len(todo), "episodes")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--cases", type=int, nargs="+", required=True)
    p.add_argument("--methods", nargs="+", choices=PRIMARY+COMPARISONS+RETAIN, default=PRIMARY)
    a = p.parse_args()
    run(a.root, a.source, a.out, a.cases, a.methods, int(os.environ["SLURM_JOB_END_TIME"])-100)
