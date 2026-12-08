"""Record a scripted color-block episode and replay its exact commands."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("PRAXIS_SIM_CACHE", str(ROOT / "assets"))

import numpy as np
from PIL import Image, ImageDraw
from praxis_sim.env import EnvConfig, SimEnv
from praxis_sim.gl import renderer_name
from praxis_sim.scene import CONTROL_HZ, SceneConfig
from praxis_sim.scripted import ScriptedPick
from praxis_sim.suite_hard import block_name
from praxis_sim.tasks import TaskConfig


def record_state(env: SimEnv, obs, seed: int):
    """Copy physics state and per-block labels after the current control tick."""
    labels = []
    for color in env.task.colours:
        xyz = env.task.free_pos(env.data, color)
        geom = env.model.geom(block_name(color)).id
        left, right = env.task.pad_contacts(env.data, geom)
        lift = env.task.lift(env.data, color)
        labels.append({
            "seed": seed, "tick": obs.tick, "time_s": obs.tick / CONTROL_HZ,
            "color": color, "is_target": color == env.task.target,
            "x_m": xyz[0], "y_m": xyz[1], "z_m": xyz[2],
            "lift_m": lift, "lift_at_least_3cm": lift >= 0.03,
            "left_pad_contact": left, "right_pad_contact": right,
            "bilateral_contact": left and right,
            "stock_task_success": bool(env.task.status.success),
        })
    physics = np.concatenate([env.data.qpos.copy(), env.data.qvel.copy(),
                              env.data.act.copy(), env.arm.q_cmd.copy()])
    frames = {key: getattr(obs, key).copy() for key in ("exterior", "wrist")
              if getattr(obs, key) is not None}
    hashes = {key: hashlib.sha256(frame.tobytes()).hexdigest()
              for key, frame in frames.items()}
    return labels, physics, frames, hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=117)
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "sample")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    cfg = EnvConfig(scene=SceneConfig(msaa_samples=0),
                    task=TaskConfig(name="pick_color_block"),
                    render=not args.no_render, render_overview=False)
    labels, states, commands, image_hashes, selected_frames = [], [], [], [], {}
    sample_ticks = {0, 21, 45, 69, 93, args.steps}
    print("Constructing the color-block simulation.", flush=True)
    with SimEnv(cfg) as env:
        obs = env.reset(args.seed)
        renderer = "disabled" if args.no_render else renderer_name()
        prompt, target = env.prompt, env.task.target
        controller = ScriptedPick()
        controller.reset(env)
        print(f"Renderer: {renderer}. Target: {target}.", flush=True)

        def capture():
            row_labels, physics, frames, hashes = record_state(env, obs, args.seed)
            labels.extend(row_labels)
            states.append(physics)
            image_hashes.append(hashes)
            if obs.tick in sample_ticks:
                selected_frames[obs.tick] = frames

        capture()
        while len(commands) < args.steps:
            for command in controller.step(obs):
                pose = command["robot_command"]["pose"]
                grip = command["target_grip"]
                commands.append(np.concatenate([pose, [grip]]))
                obs = env.step(pose, grip)
                capture()
                if obs.tick in sample_ticks:
                    print(f"Recorded tick {obs.tick}.", flush=True)
                if len(commands) >= args.steps:
                    break
        result = env.summary()

        # Reset and execute the saved prefix to test identical conditioning.
        obs = env.reset(args.seed)
        print("Replaying the saved commands.", flush=True)
        replay_states, replay_hashes, replay_labels = [], [], []
        for index in range(len(commands) + 1):
            if index:
                command = commands[index - 1]
                obs = env.step(command[:12].astype(np.float32), float(command[12]))
            row_labels, physics, _, hashes = record_state(env, obs, args.seed)
            replay_states.append(physics)
            replay_hashes.append(hashes)
            replay_labels.extend(row_labels)

    states = np.stack(states)
    replay = np.stack(replay_states)
    replay_checks = {
        "physics_equal": bool(np.array_equal(states, replay)),
        "max_abs_physics_difference": float(np.max(np.abs(states - replay))),
        "camera_pixels_equal": None if args.no_render else image_hashes == replay_hashes,
        "labels_equal": labels == replay_labels,
        "compared_states": len(states),
        "compared_camera_frames": 0 if args.no_render else 2 * len(states),
    }
    checks = ["physics_equal", "labels_equal"]
    if not args.no_render:
        checks.append("camera_pixels_equal")
    if not all(replay_checks[key] for key in checks):
        raise RuntimeError(f"Replay verification failed: {replay_checks}")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "object_labels.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(labels[0]))
        writer.writeheader()
        writer.writerows(labels)
    arrays = {"commands": np.stack(commands), "physics_states": states,
              "sample_ticks": np.array(sorted(selected_frames))}
    if not args.no_render:
        for camera in ("exterior", "wrist"):
            arrays[camera] = np.stack([selected_frames[t][camera] for t in sorted(selected_frames)])
        width, height = cfg.scene.image_width, cfg.scene.image_height
        panel = Image.new("RGB", (width * 2, (height + 28) * len(selected_frames)), "white")
        draw = ImageDraw.Draw(panel)
        for row, tick in enumerate(sorted(selected_frames)):
            y = row * (height + 28)
            for column, camera in enumerate(("exterior", "wrist")):
                draw.text((column * width + 8, y + 6),
                          f"{camera} | tick {tick} | {tick / CONTROL_HZ:.2f} s", fill="black")
                panel.paste(Image.fromarray(selected_frames[tick][camera]), (column * width, y + 28))
        panel.save(args.output / "camera_samples.png")
    np.savez_compressed(args.output / "episode_arrays.npz", **arrays)
    commit = subprocess.check_output(["git", "-C", str(ROOT / "vendor/praxis-1-oss"),
                                      "rev-parse", "HEAD"], text=True).strip()
    summary = {
        "description": "A scripted simulator episode with privileged object positions.",
        "model_predictions": "Praxis-1 model inference remains pending.",
        "task": "pick_color_block", "seed": args.seed, "target_color": target,
        "prompt": prompt, "steps": args.steps, "control_hz": CONTROL_HZ,
        "label_rows": len(labels), "renderer": renderer,
        "camera_rendering": not args.no_render,
        "stock_success_definition": "A 5 cm lift held for 0.25 s, with stock wrong-block checks.",
        "research_event_label": "lift_at_least_3cm records each block's instantaneous height above its reset rest height.",
        "results": result, "replay": replay_checks, "upstream_commit": commit,
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": {name: importlib.metadata.version(name)
                     for name in ("praxis-sim", "mujoco", "numpy", "gymnasium", "PyYAML", "pillow")},
    }
    (args.output / "episode.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
