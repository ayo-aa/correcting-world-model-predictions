"""Execute physical controls and replay saved scenes."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nndl_research.environments import TransferEnv


def check(task, seed, render=False, **scene_options):
    env = TransferEnv(task, seed, render, **scene_options)
    try:
        staged = env.observe()
        outputs = []
        for positive in (False, True, True):
            env.restore()
            positions, images = [], []

            def record(obs):
                positions.append(env.data.qpos.copy())
                if render:
                    images.append(
                        tuple(
                            hashlib.sha256(obs[view].tobytes()).digest()
                            for view in ("exterior", "wrist")
                        )
                    )

            record(env.observe())
            for pose, grip in env.scripted_chunk(positive):
                record(env.step(pose, grip))
            outcome = env.finish(record)
            outputs.append((outcome, np.stack(positions), images))
        negative, positive, replay = outputs
        repeat_error = float(np.max(abs(positive[1] - replay[1])))
        passed = (
            positive[0]["success"]
            and not negative[0]["success"]
            and positive[0]["robot_contact"]
            and repeat_error < 1e-10
            and positive[2] == replay[2]
            and not staged["contact"]
            and abs(staged["extension_m"]) < env.rules.source_travel_tolerance
            and (
                not render or (staged["fixture_visible"] and staged["executed_visible"])
            )
        )
        if task != "drawer":
            passed &= (
                not positive[0]["fixture_contact"]
                and positive[0]["max_extension_m"] < env.rules.source_travel_tolerance
            )
        return dict(
            task=task,
            seed=seed,
            passed=bool(passed),
            negative=negative[0],
            positive=positive[0],
            replay_qpos_max_abs=repeat_error,
            replay_rgb_exact=(positive[2] == replay[2]) if render else None,
            staged_fixture_visible=staged["fixture_visible"],
            staged_target_visible=staged["executed_visible"],
            scene_scheme=env.scene_scheme,
            layout_family=env.layout_family,
            layout_region=env.layout_region,
            approach_yaw_deg=env.approach_yaw_deg,
            target_start_xy_m=env.start[:2].tolist(),
            staged_pinch_error_m=env.staging_position_error_m,
            staged_rotation_error_deg=env.staging_rotation_error_deg,
            rejected_placements=env.rejected_placements,
        )
    finally:
        env.close()


def lift_motion_diagnostic(seed, render=False, **scene_options):
    env = TransferEnv("lift", seed, render, **scene_options)
    try:
        start = env.observe()
        observations = [start]
        for pose, grip in env.scripted_lift_motion_diagnostic():
            observations.append(env.step(pose, grip))
        end = observations[-1]
        return dict(
            name="scripted_lift_motion_diagnostic",
            seed=seed,
            command_count=end["tick"],
            duration_s=end["time_s"] - start["time_s"],
            native_lift_m=float(end["target_xyz"][2] - start["target_xyz"][2]),
            native_displacement_px=float(
                np.linalg.norm(end["target_xy_px"] - start["target_xy_px"])
            ),
            staged_visible=start["executed_visible"],
            end_visible=end["executed_visible"],
            visible_sample_count=(
                sum(o["executed_visible"] for o in observations) if render else None
            ),
        )
    finally:
        env.close()


def write_preview(tasks, seed, output, **scene_options):
    """Write a camera contact sheet and an animation of the physical controls."""
    from PIL import Image, ImageDraw

    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for task in tasks:
        env = TransferEnv(task, seed, render=True, **scene_options)
        try:
            frames = []
            start = env.data.time

            def capture(obs, phase):
                image = Image.fromarray(obs["exterior"]).resize((384, 216))
                draw = ImageDraw.Draw(image)
                label = f"{task.capitalize()} | {phase} | {obs['time_s'] - start:.2f} s"
                draw.rectangle((0, 0, 384, 19), fill=(22, 24, 27))
                draw.text((7, 3), label, fill="white")
                frames.append(image)

            capture(env.observe(), "Staged")
            for pose, grip in env.scripted_chunk():
                capture(env.step(pose, grip), "Scripted command")
            outcome = env.finish(lambda obs: capture(obs, "Fixed continuation"))
            if not outcome["success"]:
                raise RuntimeError(f"The {task} positive control failed")
            rows.append(frames)
        finally:
            env.close()
    sheet = Image.new("RGB", (3 * 384, 216 * len(rows)))
    for y, row in enumerate(rows):
        for x, frame in enumerate((row[0], row[21], row[-1])):
            sheet.paste(frame, (384 * x, 216 * y))
    sheet.save(output / "task-controls.jpg", quality=90)
    clip = []
    for i in range(max(map(len, rows))):
        frame = Image.new("RGB", (384 * len(rows), 216))
        for x, row in enumerate(rows):
            frame.paste(row[min(i, len(row) - 1)], (384 * x, 0))
        clip.append(frame)
    clip[0].save(
        output / "task-controls.webp",
        format="WEBP",
        save_all=True,
        append_images=clip[1:],
        duration=90,
        loop=0,
        quality=75,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["lift", "push", "drawer"], action="append")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--render", action="store_true")
    parser.add_argument(
        "--preview-dir",
        type=Path,
        help="Write physical control camera images and animation.",
    )
    parser.add_argument(
        "--lift-motion-diagnostic",
        action="store_true",
        help="Measure scripted block motion over 21 commands.",
    )
    parser.add_argument(
        "--scene-scheme", choices=["legacy", "source-v1"], default="legacy"
    )
    parser.add_argument(
        "--fixture-variant", choices=["standard", "wide"], default="standard"
    )
    args = parser.parse_args()
    options = dict(scene_scheme=args.scene_scheme, fixture_variant=args.fixture_variant)
    tasks = args.task or (
        ("lift", "push")
        if args.scene_scheme == "source-v1"
        else ("lift", "push", "drawer")
    )
    if args.lift_motion_diagnostic:
        print(
            json.dumps(
                lift_motion_diagnostic(args.seed, args.render, **options), indent=2
            )
        )
        sys.exit(0)
    if args.preview_dir:
        write_preview(tasks, args.seed, args.preview_dir, **options)
    reports = [check(task, args.seed, args.render, **options) for task in tasks]
    print(json.dumps(reports, indent=2))
    sys.exit(int(any(not r["passed"] for r in reports)))
