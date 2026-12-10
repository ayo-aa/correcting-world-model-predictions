"""Record one Praxis DROID episode on the simulator's 15 Hz command clock."""

import argparse
import json
from pathlib import Path


def record(cfg, seed, destination):
    import numpy as np
    import yaml
    from praxis import single_arm
    from praxis.sim.config import to_dict
    from praxis.sim.env import SimEnv
    from praxis.sim.loop import (
        FrameCheck,
        History,
        ModelPolicy,
        check_model_paths,
        select_egl_device,
    )
    from praxis.sim.scene import CONTROL_HZ
    from praxis.sim.video import VideoWriter, overlay_text

    if cfg.policy.type != "model":
        raise ValueError("The paired recorder requires policy.type=model.")
    check_model_paths(cfg)
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "config.yaml").write_text(
        yaml.safe_dump(to_dict(cfg), sort_keys=False)
    )
    select_egl_device(cfg.render.egl_device)
    env = SimEnv(cfg.env_config())
    policy = None
    try:
        obs = env.reset(seed)
        check = FrameCheck()
        check(obs)
        history = History()
        history.push(obs)
        policy = ModelPolicy.from_config(cfg, env.prompt)
        policy.reset(env, seed)
        session = policy.session
        height, width = policy.canvas_hw
        tile_width = width // 2
        tol = session.state.aspect_tol
        if tol is None:
            tol = single_arm.ASPECT_TOL

        def exterior_tile(image):
            return (
                single_arm._tile_view(
                    image, height, tile_width, tol, session.state.antialias
                )[0]
                .permute(1, 2, 0)
                .numpy()
            )

        start_pose = obs.ee_pose.copy()
        start_cube = env.task.cube_pos(env.data).copy()
        call = 0
        success_tick = None
        done = False
        with VideoWriter(
            destination / "paired.mp4", fps=CONTROL_HZ, crf=cfg.output.video_crf
        ) as video:
            while not done and obs.tick < env.max_ticks:
                result = session.step(history.obs_dict())
                frames = (
                    session.decode_video(result)
                    .permute(0, 2, 3, 1)
                    .contiguous()
                    .cpu()
                    .numpy()
                )
                poses, grips = single_arm.wire_to_arrays(result.commands)
                if len(frames) != len(poses) or len(poses) == 0:
                    raise ValueError(
                        "Each returned command must have one decoded frame."
                    )
                ticks, actual_views, observed_poses, cube_positions, observed_grips = (
                    [],
                    [],
                    [],
                    [],
                    [],
                )
                joint_start, joint_end, grip_targets, ik_misses, post_views = (
                    [],
                    [],
                    [],
                    [],
                    [],
                )
                for row, (pose, grip) in enumerate(zip(poses, grips, strict=True)):
                    previous_tick = obs.tick
                    # The pinned demonstration format stores the image before its command.
                    actual = exterior_tile(obs.exterior)
                    joint_start.append(env.arm.q_cmd.copy())
                    obs = env.step(pose, float(grip))
                    if obs.tick != previous_tick + 1:
                        raise ValueError("One command must advance one simulator tick.")
                    check(obs)
                    history.push(obs)
                    joint_end.append(env.arm.q_cmd.copy())
                    grip_targets.append(env.arm.grip_cmd)
                    ik_misses.append(-1 if obs.ik is None else int(obs.ik.miss))
                    post_views.append(exterior_tile(obs.exterior))
                    predicted = frames[row, :, :tile_width]
                    actual_views.append(actual)
                    ticks.append(obs.tick)
                    observed_poses.append(obs.ee_pose.copy())
                    cube_positions.append(env.task.cube_pos(env.data).copy())
                    observed_grips.append(float(obs.grip))
                    left = overlay_text(predicted, ["Praxis prediction | exterior"])
                    right = overlay_text(
                        actual,
                        [
                            f"Simulator | tick {previous_tick} | {previous_tick / CONTROL_HZ:.2f} s"
                        ],
                    )
                    video.write(np.concatenate((left, right), axis=1))
                    if env.task.status.success and success_tick is None:
                        success_tick = obs.tick
                    done = (
                        cfg.episodes.stop_on_success
                        and success_tick is not None
                        and obs.tick - success_tick
                        >= round(cfg.episodes.after_success_s * CONTROL_HZ)
                    )
                    if done or obs.tick >= env.max_ticks:
                        break
                n = len(ticks)
                np.savez_compressed(
                    destination / f"call_{call:03d}.npz",
                    seed=result.seed,
                    depth=result.depth,
                    proposed_pose=poses,
                    proposed_grip=grips,
                    normalized_action=result.action_rows_norm,
                    relative_action=result.action_rel,
                    executed_row=np.arange(n),
                    pre_step_tick=np.asarray(ticks) - 1,
                    post_step_tick=ticks,
                    joint_target_start=joint_start,
                    joint_target_end=joint_end,
                    applied_grip=grip_targets,
                    ik_miss=ik_misses,
                    post_step_exterior=post_views,
                    post_step_pose=observed_poses,
                    post_step_grip=observed_grips,
                    post_step_cube_xyz=cube_positions,
                    predicted_exterior=frames[:n, :, :tile_width],
                    observed_exterior=actual_views,
                )
                call += 1
        if video.frames != obs.tick:
            raise ValueError(
                "The video frame count must match the executed tick count."
            )
        summary = dict(
            seed=seed,
            calls=call,
            fps=CONTROL_HZ,
            frames=video.frames,
            prompt=env.prompt,
            initial_pose=start_pose.tolist(),
            initial_cube=start_cube.tolist(),
            success_tick=success_tick,
            simulator=env.summary(),
            pairing="Returned prediction row i and exterior observation immediately before executing command i, using the demonstration row convention.",
        )
        (destination / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    finally:
        if policy is not None:
            policy.close()
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument(
        "--output", required=True, type=Path, help="New episode directory."
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    from praxis.sim.config import load_config

    cfg = load_config(
        args.config,
        [
            *args.set,
            f"episodes.seeds=[{args.seed}]",
            "viewer.enabled=false",
            "policy.decode_video=true",
        ],
    )
    record(cfg, args.seed, args.output)


if __name__ == "__main__":
    main()
