"""Collect matched Praxis forecasts and outcomes, coordinated by episode."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

import numpy as np

TASKS = ("peg_in_hole_6mm", "stack_three_blocks")
SEEDS = {"pilot": range(2000, 2004), "train": range(2100, 2132), "eval": range(2200, 2208)}
SPLIT = {seed: split for split, seeds in SEEDS.items() for seed in seeds}
# Include held-out scenes early even if the longest worker gets a short allocation.
ORDER = list(SEEDS["pilot"])
for i, seed in enumerate(SEEDS["train"]):
    ORDER.append(seed)
    if i % 4 == 3:
        ORDER.append(SEEDS["eval"][i // 4])
CASES = [(task, seed) for seed in ORDER for task in TASKS]


@contextmanager
def lock(path, *, wait=False):
    """Let the OS release the claim if Slurm stops a worker."""
    with path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError:
            yield False
            return
        yield True


def configure(output, settings):
    with lock(output / ".settings.lock", wait=True):
        manifest = output / "settings.json"
        if manifest.exists():
            if manifest.read_text() != settings:
                raise ValueError("Use a separate output directory for changed settings")
        else:
            temp = output / ".settings.tmp"
            temp.write_text(settings)
            temp.replace(manifest)


def verify_replay(cfg, folder, record):
    """Re-execute saved commands from reset and compare all pre/post physics states."""
    from praxis_sim.env import SimEnv

    options = cfg.env_config()
    options.render = False
    env = SimEnv(options)
    tick = 0
    try:
        env.reset(record["scene_seed"])
        for index in range(record["calls"]):
            with np.load(folder / f"call_{index:03d}.npz", allow_pickle=False) as chunk:
                rows = chunk["executed_row"]
                times = np.arange(tick, tick + len(rows) + 1)
                for name, expected in (("observed_tick", times), ("pre_step_tick", times[:-1]),
                                       ("post_step_tick", times[1:]), ("executed_row", np.arange(len(rows)))):
                    np.testing.assert_array_equal(chunk[name], expected)
                q, v = chunk["qpos"], chunk["qvel"]
                poses, grips = chunk["proposed_pose"], chunk["proposed_grip"]
                if not len(rows) or len(q) != len(times) or len(v) != len(times):
                    raise ValueError("Missing command or simulator state")
                for i in range(len(times)):
                    if i:
                        env.step(poses[i-1], float(grips[i-1]))
                        tick += 1
                    np.testing.assert_allclose(env.data.qpos, q[i], rtol=0, atol=1e-8, equal_nan=False)
                    np.testing.assert_allclose(env.data.qvel, v[i], rtol=0, atol=1e-8, equal_nan=False)
        if tick != record["ticks"]:
            raise ValueError("Inconsistent episode duration")
        return tick
    finally:
        env.close()


def physical_state(env, bodies):
    """Return simulator labels at a command boundary, including the board pose."""
    data = env.data
    state = dict(
        object_xyz=data.xpos[bodies].copy(),
        object_quat_wxyz=data.xquat[bodies].copy(),
        joint_target=env.arm.q_cmd.copy(),
        qpos=data.qpos.copy(),
        qvel=data.qvel.copy(),
    )
    task = env.task
    if task.name == TASKS[0]:
        state.update(
            peg_offset_xy=task.to_board(task.cube_pos(data)),
            peg_depth_m=task.board_top() - task.peg_bottom(data),
            peg_tilt_deg=task.tilt_deg(data),
            peg_released=task.released(data),
        )
    else:
        state["tower_height_blocks"] = len(task.tower(data))
    return state


def step_with_features(session, history, steps):
    """Pool the latest noised chunk that the action expert reads at each step."""
    from praxis import model

    features = []
    original = model.run_expert_on_taps_k

    def capture(expert, taps, *args, **kwargs):
        start, length = kwargs["noised_span"]
        f, p = kwargs["frames_per_chunk"], kwargs["tokens_per_frame"]
        end = start + length
        if length != f * p * kwargs["n_chunks"]:
            raise ValueError("Unexpected token layout in the noised span")
        # The action expert and these reductions run on the same CUDA stream.
        pooled = [tap[0, end-f*p:end].reshape(f, p, -1).float().mean(1)
                  for tap in taps]
        features.append(pooled)
        return original(expert, taps, *args, **kwargs)

    with patch.object(model, "run_expert_on_taps_k", capture):
        result = session.step(history.obs_dict())
    if len(features) != steps:
        raise ValueError(f"Captured {len(features)} expert calls, expected {steps}")
    pooled = np.stack([[x.detach().cpu().numpy() for x in step] for step in features])
    if not np.isfinite(pooled).all():
        raise ValueError("Nonfinite encoder features")
    return result, pooled


def episode(cfg, env, policy, seed, folder):
    import torch
    from praxis import single_arm
    from praxis.sim.loop import FrameCheck, History
    from praxis.sim.scene import CONTROL_HZ

    started = time.monotonic()
    obs = env.reset(seed)
    policy.prompt = env.prompt
    policy.reset(env, seed)
    session = policy.session
    check, history = FrameCheck(), History()
    check(obs)
    history.push(obs)
    height, width = policy.canvas_hw
    tol = session.state.aspect_tol
    if tol is None:
        tol = single_arm.ASPECT_TOL
    names = body_names(env)
    bodies = [env.model.body(name).id for name in names]
    call = 0
    success_tick = None
    complete = False
    while not complete:
        result, features = step_with_features(session, history, cfg.sampler.num_steps)
        frames = session.decode_video(result).permute(0, 2, 3, 1).contiguous().cpu().numpy()
        poses, grips = single_arm.wire_to_arrays(result.commands)
        if not len(poses) or len(poses) != len(frames):
            raise ValueError("The number of commands and predicted frames must match")
        if not np.isfinite(poses).all() or not np.isfinite(grips).all():
            raise ValueError("Nonfinite Praxis commands")
        observations = [obs]
        labels = [physical_state(env, bodies)]
        contacts = []
        misses, applied = [], []

        def contact_sample(tick):
            contacts.extend((tick, int(c.geom1), int(c.geom2)) for c in env.data.contact)

        contact_sample(obs.tick)
        for pose, grip in zip(poses, grips, strict=True):
            obs = env.step(pose, float(grip))
            if obs.tick != observations[-1].tick + 1:
                raise ValueError("Unexpected simulator tick")
            check(obs)
            history.push(obs)
            observations.append(obs)
            labels.append(physical_state(env, bodies))
            contact_sample(obs.tick)
            misses.append(-1 if obs.ik is None else int(obs.ik.miss))
            applied.append(env.arm.grip_cmd)
            if env.task.status.success and success_tick is None:
                success_tick = obs.tick
            complete = (obs.tick >= env.max_ticks or
                        (success_tick is not None and obs.tick-success_tick >= CONTROL_HZ))
            if complete:
                break
        ticks = np.array([o.tick for o in observations])
        canvas = single_arm.tile_clip(
            np.stack([o.exterior for o in observations]),
            np.stack([o.wrist for o in observations]),
            height, width // 2, tol, antialias=session.state.antialias,
        )[0].permute(1, 2, 3, 0).byte().contiguous().numpy()
        n = len(ticks) - 1
        if frames[:n].shape != canvas[:-1].shape or check.bad_ticks:
            raise ValueError("Invalid image pairing or missing camera view")
        path = folder / f"call_{call:03d}.npz"
        np.savez_compressed(
            path, seed=result.seed, depth=result.depth, encoder_features=features,
            proposed_pose=poses, proposed_grip=grips,
            normalized_action=result.action_rows_norm, relative_action=result.action_rel,
            executed_row=np.arange(n), pre_step_tick=ticks[:-1], post_step_tick=ticks[1:],
            observed_tick=ticks, observed_canvas=canvas, predicted_canvas=frames[:n],
            observed_pose=[o.ee_pose for o in observations], observed_grip=[o.grip for o in observations],
            applied_grip=applied, ik_miss=misses,
            contacts_tick_geom1_geom2=np.asarray(contacts, dtype=np.int32).reshape(-1, 3),
            **{key: np.stack([s[key] for s in labels]) for key in labels[0]},
        )
        call += 1
        print(f"{env.task.name} scene {seed} call {call} tick {obs.tick} features {features.shape}", flush=True)

    return dict(
        task=env.task.name, scene_seed=seed, sampler_offset=cfg.session.seed,
        first_sampler_seed=cfg.session.seed + getattr(cfg.session, "seed_stride", 1000) * seed,
        split=SPLIT[seed], job_id=os.getenv("SLURM_JOB_ID"),
        prompt=env.prompt, calls=call, ticks=obs.tick, fps=CONTROL_HZ,
        success_tick=success_tick, simulator=env.summary(), object_names=names,
        geom_names=[env.model.geom(i).name for i in range(env.model.ngeom)],
        feature_axes=["Euler step", "encoder tap", "latent frame", "channel"],
        pooling="Mean over spatial tokens of the latest noised chunk, before the action expert.",
        pairing="Predicted row i pairs with observed row i before command i. Row i+1 records the outcome.",
        cameras=["exterior", "wrist"], contact_sampling="At each observed tick",
        wall_s=time.monotonic()-started, gpu=torch.cuda.get_device_name(),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
    )


def body_names(env):
    names = [obj.name for obj in env.task.objects()]
    if env.task.name == TASKS[0]:
        names.append("board")
    return names


def smoke(cfg, output):
    from praxis_sim.env import SimEnv
    from praxis_sim.robot import pose7_to_pos_rot, pos_rot_to_pose12

    output.mkdir(parents=True, exist_ok=True)
    for task, seed in CASES:
        cfg.task.name = task
        options = cfg.env_config()
        options.render = False
        env = SimEnv(options)
        try:
            obs = env.reset(seed)
            initial = env.data.qpos.copy(), env.data.qvel.copy()
            names = body_names(env)
            bodies = [env.model.body(name).id for name in names]
            command = pos_rot_to_pose12(*pose7_to_pos_rot(obs.ee_pose))
            start_grip = float(obs.grip)
            obs = env.step(command, start_grip)
            values = physical_state(env, bodies)
            assert all(np.isfinite(v).all() for v in values.values())
            assert obs.tick == 1 and env.max_ticks == (381 if task == TASKS[0] else 477)
            with TemporaryDirectory(dir=output) as tmp:
                folder = Path(tmp)
                with lock(folder / ".test") as owned, lock(folder / ".test") as collision:
                    assert owned and not collision
                np.savez_compressed(folder / "call_000.npz", executed_row=[0], proposed_pose=[command],
                                    proposed_grip=[start_grip], observed_tick=[0, 1],
                                    pre_step_tick=[0], post_step_tick=[1],
                                    qpos=[initial[0], env.data.qpos], qvel=[initial[1], env.data.qvel])
                verify_replay(cfg, folder, {"scene_seed": seed, "calls": 1, "ticks": 1})
            print(task, seed, env.prompt, env.max_ticks, names)
        finally:
            env.close()
    print(f"Verified {len(CASES)} scene resets, command replays and exclusive claims in {output}")


def run(cfg, output):
    from praxis.sim.config import to_dict
    from praxis.sim.env import SimEnv
    from praxis.sim.loop import ModelPolicy, check_model_paths, select_egl_device

    deadline = int(os.getenv("SLURM_JOB_END_TIME", "0")) or float("inf")
    check_model_paths(cfg)
    output.mkdir(parents=True, exist_ok=True)
    identity = {"config": to_dict(cfg), "recorder_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "cases": [{"task": task, "seed": seed, "split": SPLIT[seed]} for task, seed in CASES]}
    configure(output, json.dumps(identity, indent=2, sort_keys=True))
    select_egl_device(cfg.render.egl_device)
    policy = None
    longest = 0.0
    saved = 0
    try:
        for task, seed in CASES:
            name = f"{task}-{seed}"
            destination = output / name
            with lock(output / f".{name}.lock") as acquired:
                if not acquired:
                    continue
                if destination.exists():
                    record = json.loads((destination / "summary.json").read_text())
                    if (record["task"], record["scene_seed"], record["split"]) != (task, seed, SPLIT[seed]):
                        raise ValueError(f"Invalid episode {name}")
                    if record["calls"] < 1 or record["replayed_ticks"] != record["ticks"]:
                        raise ValueError(f"Unverified episode {name}")
                    for i in range(record["calls"]):
                        if (destination / f"call_{i:03d}.npz").stat().st_size <= 0:
                            raise ValueError(f"Empty call in {name}")
                    continue
                if deadline - time.time() < 90 + max(60, 1.5*longest):
                    print(f"Paused before {name}. This worker saved {saved} episodes.", flush=True)
                    return 75
                if SPLIT[seed] != "pilot" and not any(
                    (output / f"{task}-{prior}" / "summary.json").is_file() for prior in SEEDS["pilot"]
                ):
                    # A concurrent worker still owns the pilot. Never expand an unchecked task.
                    continue
                print(f"Claimed {SPLIT[seed]} {name}", flush=True)
                cfg.task.name = task
                if policy is None:
                    policy = ModelPolicy.from_config(cfg, "")
                folder = output / ("." + name + ".partial")
                if folder.exists():
                    shutil.rmtree(folder)
                folder.mkdir()
                env = SimEnv(cfg.env_config())
                try:
                    result = episode(cfg, env, policy, seed, folder)
                finally:
                    env.close()
                result["replayed_ticks"] = verify_replay(cfg, folder, result)
                summary = json.dumps(result, indent=2, default=lambda x: x.item(), allow_nan=False)
                (folder / "summary.json").write_text(summary)
                folder.rename(destination)
                saved += 1
                longest = max(longest, result["wall_s"])
                print(f"Saved {name} with {result['replayed_ticks']} replayed ticks in {result['wall_s']:.1f} seconds",
                      flush=True)
    finally:
        if policy is not None:
            policy.close()
    print(f"This worker saved {saved} episodes.", flush=True)
    return 0


def main():
    from praxis_sim.config import load_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config, [
        *args.set, "task.prompt=null", "task.time_limit_s=null", "session.seed=0",
        "policy.type=model", "viewer.enabled=false", "output.video=false",
        "policy.decode_video=true", "model.action_cuda_graphs=false",
        "sampler.cfg_scale=1.0", f"episodes.seeds={json.dumps(ORDER)}", f"task.name={TASKS[0]}",
    ])
    if args.smoke:
        return smoke(cfg, args.output)
    return run(cfg, args.output)


if __name__ == "__main__":
    raise SystemExit(main())
