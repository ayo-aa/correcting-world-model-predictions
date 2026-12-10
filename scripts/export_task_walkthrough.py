"""Render a self-contained walkthrough of the three seed-zero physical controls."""

from __future__ import annotations

import argparse
import base64
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TEMPLATE = Path(__file__).parent / "templates" / "task-walkthrough.fragment.html"


def metric(env, obs):
    if env.task == "lift":
        return float(obs["target_xyz"][2] - env.start[2])
    if env.task == "push":
        return float(np.linalg.norm(obs["target_xyz"][:2] - env.goal))
    return float(obs["extension_m"])


def frame(env, obs, start_time, kind, grip, **fields):
    stream = BytesIO()
    Image.fromarray(obs["exterior"]).save(stream, format="WEBP", quality=80, method=5)
    return dict(
        kind=kind,
        time=round(obs["time_s"] - start_time, 6),
        image=base64.b64encode(stream.getvalue()).decode("ascii"),
        uv=obs["target_xy_px"].round(3).tolist(),
        visible=bool(obs["executed_visible"]),
        grip=float(grip),
        value=metric(env, obs),
        contact=bool(obs["contact"]),
        contactEver=bool(env.audit["robot_contact"]),
        **fields,
    )


def episode(task):
    from nndl_research.environments import TransferEnv

    env = TransferEnv(task, 0, render=True)
    try:
        obs = env.observe()
        start_time = obs["time_s"]
        frames = [frame(env, obs, start_time, "start", env.arm.grip_cmd)]
        for command, (pose, grip) in enumerate(env.scripted_chunk(True), start=1):
            previous = obs
            obs = env.step(pose, grip)
            if command % 3 == 0:
                frames.append(
                    frame(
                        env,
                        obs,
                        start_time,
                        "command",
                        grip,
                        command=command,
                        xyz=pose[:3].round(7).tolist(),
                        beforeTime=previous["time_s"] - start_time,
                        beforeValue=metric(env, previous),
                    )
                )
        before = obs
        result = env.finish()
        obs = env.observe()
        frames.append(
            frame(
                env,
                obs,
                start_time,
                "end",
                env.arm.grip_cmd,
                beforeTime=before["time_s"] - start_time,
                beforeValue=metric(env, before),
            )
        )
        return dict(
            frames=frames,
            success=result["success"],
            prompt=env.prompt,
            landmark="drawer-front center"
            if task == "drawer"
            else f"{env.color} block center",
            metric={
                "lift": "Block height gain",
                "push": "Distance to goal center",
                "drawer": "Drawer extension",
            }[task],
            continuation={
                "lift": "Raise the hand 10 cm vertically over 1.00 s",
                "push": "Hold final actuator targets for 0.50 s",
                "drawer": "Hold final actuator targets for 0.50 s",
            }[task],
            rule={
                "lift": "Final height gain ≥ 3 cm",
                "push": "On table and within 3 cm throughout final 0.25 s",
                "drawer": "Extension > 5 cm throughout 0.50 s",
            }[task],
        )
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    records = {task: episode(task) for task in ("lift", "push", "drawer")}
    template = TEMPLATE.read_text()
    if template.count("WALKTHROUGH_OBSERVATIONS") != 1:
        raise ValueError("The template needs one observation placeholder")
    output = template.replace(
        "WALKTHROUGH_OBSERVATIONS",
        json.dumps(records, separators=(",", ":"), allow_nan=False),
    )
    if len(output.encode()) >= 1_000_000:
        raise ValueError("The inline walkthrough exceeds the display size")
    args.output.write_text(output)
    for task, record in records.items():
        print(
            task,
            len(record["frames"]),
            record["frames"][-1]["value"],
            record["success"],
        )
    print("Bytes", len(output.encode()))


if __name__ == "__main__":
    main()
