"""Compare placements in the Praxis simulator from a common state.

The scripted controller uses privileged object poses to pick and carry. At
the final descent, each alternative changes only the horizontal target. The
simulator scores success through the scripted retreat. The traces measure
physical outcomes under scripted commands. Praxis inference runs separately.

One file holds all alternatives for a task, scene and mass. The first axis
indexes alternatives. Observation zero precedes the first alternative command.
Observation i+1 records the outcome of command i. The prefix and command rows
use the DROID convention [xyz, row-major rotation, grip]. Distances use metres.
Keep every alternative from a seed in its assigned split. The eval split
holds back scenes, an extra action and an extra mass from training. These
scenes support development checks. Future confirmatory tests use fresh seeds.
"""

import argparse
import copy
import hashlib
import os
from pathlib import Path

import mujoco
import numpy as np
from praxis_sim.config import load_config
from praxis_sim.env import SimEnv
from praxis_sim.scene import CONTROL_HZ
from praxis_sim.scripted import ScriptedPick, min_jerk

PEG = "peg_in_hole_6mm"
STACK = "stack_three_blocks"
SEEDS = {"train": range(2100, 2132), "eval": range(2200, 2208)}
MASSES = {"train": (1.0, 1.5), "eval": (1.0, 1.5, 2.0)}


def settings(config, assets, task):
    cfg = load_config(
        str(config),
        [
            f"scene.assets_dir={assets.resolve()}",
            "scene.download=false",
            f"task.name={task}",
            "task.prompt=null",
            "task.time_limit_s=null",
            "policy.type=scripted",
            "output.video=false",
            "viewer.enabled=false",
        ],
    )
    return cfg.env_config()


def placements(env, seed, split, *, boundary=False):
    """Generate a fixed command sequence under nominal physics for all masses."""
    env.reset(seed)
    policy = ScriptedPick()
    policy.reset(env)
    steps = env.task.oracle_steps(env.data)
    rows = np.column_stack(
        (policy.plan_pos, policy.plan_rot.reshape(-1, 9), policy.plan_grip)
    ).astype(np.float32)
    if len(rows) > env.max_ticks:
        raise ValueError("Script exceeds task duration")
    # The last opening of the fingers follows the final descent.
    release = np.flatnonzero((rows[1:, -1] < 1) & (rows[:-1, -1] == 1)) + 1
    if len(release) != len(steps):
        raise ValueError("Unexpected grip schedule")
    descend = round((steps[-1].place_s or policy.cfg.descend_s) * CONTROL_HZ)
    branch = int(release[-1]) - descend
    if branch < 1 or descend < 2:
        raise ValueError("Missing final descent")
    # Sample near the clearance or centering limit and beyond it.
    x, y = (6, 15) if env.task.name == PEG else (20, 30)
    offsets = [(0, 0), (x, 0), (-x, 0), (0, y), (0, -y)]
    if boundary:
        if split != "train":
            raise ValueError("Boundary exploration is restricted to training scenes")
        distances = range(8, 14) if env.task.name == PEG else range(22, 28)
        offsets = [(0, sign * mm) for mm in distances for sign in (-1, 1)]
    elif split == "eval":
        offsets.append((x, x))
    offsets = np.asarray(offsets, dtype=float) / 1000
    alternatives = np.repeat(rows[None, branch:], len(offsets), axis=0)
    # Finish shifting the gripper while the object still clears the target.
    ramp = min_jerk(np.arange(1, alternatives.shape[1] + 1) / (descend // 2))
    alternatives[:, :, :2] += offsets[:, None, :] * ramp[None, :, None]
    return rows[:branch], alternatives, offsets


def integration_state(env):
    fields = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(env.model, fields))
    mujoco.mj_getState(env.model, env.data, state, fields)
    return np.r_[state, env.arm.q_cmd, env.arm.grip_cmd, env.tick_count]


def labels(env, bodies):
    d, task = env.data, env.task
    obs = dict(
        object_xyz=d.xpos[bodies].copy(),
        object_quat_wxyz=d.xquat[bodies].copy(),
        qpos=d.qpos.copy(),
        qvel=d.qvel.copy(),
        joint_target=env.arm.q_cmd.copy(),
        ee_pose=env.arm.ee_pose(),
        grip=env.arm.grip(),
        contacts=d.ncon,
        success=task.status.success,
        progress=task.status.metrics["progress"],
    )
    if task.name == PEG:
        obs.update(
            peg_offset_xy=task.to_board(task.cube_pos(d)),
            peg_depth_m=task.board_top() - task.peg_bottom(d),
            peg_tilt_deg=task.tilt_deg(d),
            peg_released=task.released(d),
        )
    else:
        obs["tower_height_blocks"] = len(task.tower(d))
    return obs


def run_group(env, seed, split, mass_scale, plan):
    """Change mass and inertia together and restore the full state for each action."""
    if seed not in SEEDS[split] or mass_scale not in MASSES[split]:
        raise ValueError("Case belongs to a different split")
    prefix, alternatives, offsets = plan
    model, arm = env.model, env.arm
    names = [obj.name for obj in env.task.objects()]
    moving = [model.body(name).id for name in names]
    if env.task.name == PEG:
        names.append("board")
    bodies = [model.body(name).id for name in names]
    base_mass = model.body_mass[moving].copy()
    base_inertia = model.body_inertia[moving].copy()
    try:
        model.body_mass[moving] = base_mass * mass_scale
        model.body_inertia[moving] = base_inertia * mass_scale
        mujoco.mj_setConst(model, env.data)
        env.reset(seed)
        initial = env.data.xpos[bodies].copy()
        for cmd in prefix:
            env.step(cmd[:12], float(cmd[12]))
        initial_state = integration_state(env)
        snapshot = mujoco.MjData(model)
        mujoco.mj_copyData(snapshot, model, env.data)
        status = copy.deepcopy(env.task.status)
        q, grip = arm.q_cmd.copy(), arm.grip_cmd
        misses, bad_rows = arm.ik_misses, arm.bad_rows
        traces, ik_misses, off_table = [], [], []
        for commands in alternatives:
            mujoco.mj_copyData(env.data, model, snapshot)
            env.tick_count = len(prefix)
            env.task.status = copy.deepcopy(status)
            arm.q_cmd, arm.grip_cmd = q.copy(), grip
            arm.ik_misses, arm.bad_rows = misses, bad_rows
            if not np.array_equal(integration_state(env), initial_state):
                raise RuntimeError("The simulator failed to restore a matched start")
            trace = [labels(env, bodies)]
            for cmd in commands:
                env.step(cmd[:12], float(cmd[12]))
                trace.append(labels(env, bodies))
            if arm.bad_rows or not np.isfinite(integration_state(env)).all():
                raise ValueError("Invalid simulation")
            traces.append(trace)
            ik_misses.append(arm.ik_misses)
            off_table.append(env.task.status.failed)
        data = {
            key: np.array([[obs[key] for obs in trace] for trace in traces])
            for key in traces[0][0]
        }
        if not all(np.isfinite(value).all() for value in data.values()):
            raise ValueError("Nonfinite observation")
        return dict(
            task=env.task.name,
            seed=seed,
            split=split,
            smoke_scene=seed in (2100, 2200),
            source="scripted_pick",
            object_names=names,
            initial_xyz=initial,
            mass_scale=mass_scale,
            moving_body_mass_kg=model.body_mass[moving].copy(),
            held_out_mass=mass_scale not in MASSES["train"],
            held_out_action=(split == "eval") & (np.arange(len(offsets)) >= 5),
            offset_xy_m=offsets,
            prefix=prefix,
            commands=alternatives,
            branch_tick=len(prefix),
            branch_state=initial_state,
            control_hz=CONTROL_HZ,
            ik_misses=ik_misses,
            object_off_table=off_table,
            **data,
        )
    finally:
        model.body_mass[moving] = base_mass
        model.body_inertia[moving] = base_inertia
        mujoco.mj_setConst(model, env.data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=["all", *SEEDS], default="all")
    parser.add_argument("--boundary", action="store_true",
                        help="Use finer placement offsets on training scenes only.")
    parser.add_argument(
        "--limit", type=int, help="First N seeds in each selected split"
    )
    args = parser.parse_args()
    if args.boundary and args.split != "train":
        parser.error("--boundary requires --split train")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    digest = hashlib.sha256(
        Path(__file__).read_bytes()
        + args.config.read_bytes()
        + mujoco.__version__.encode()
        + np.__version__.encode()
    ).hexdigest()
    for split, seeds in SEEDS.items():
        if args.split not in ("all", split):
            continue
        root = args.output / split
        root.mkdir(parents=True, exist_ok=True)
        groups = rollouts = 0
        for task in (PEG, STACK):
            with SimEnv(settings(args.config, args.assets, task)) as env:
                for seed in seeds[: args.limit]:
                    plan = placements(env, seed, split, boundary=args.boundary)
                    for mass in MASSES[split]:
                        path = root / f"{task}-{seed}-mass{mass:.1f}.npz"
                        if path.exists():
                            with np.load(path, allow_pickle=False) as old:
                                if (
                                    old["digest"] != digest
                                    or old["seed"] != seed
                                    or old["mass_scale"] != mass
                                    or old["split"] != split
                                    or old["task"] != task
                                    or not np.array_equal(old["commands"], plan[1])
                                ):
                                    raise ValueError(f"Check existing case {path}")
                        else:
                            data = run_group(env, seed, split, mass, plan)
                            tmp = root / f".{path.name}.{os.getpid()}.npz"
                            try:
                                np.savez_compressed(tmp, digest=digest, boundary=args.boundary, **data)
                                tmp.replace(path)
                            finally:
                                tmp.unlink(missing_ok=True)
                        groups += 1
                        rollouts += len(plan[1])
                    print(
                        f"{split} {task} seed={seed} groups={groups} rollouts={rollouts}",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
