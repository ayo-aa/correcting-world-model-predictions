"""Verify a completed Praxis paired recording and print its episode summary as JSON."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import subprocess
from zipfile import BadZipFile

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(episode):
    summary = json.loads((episode / "summary.json").read_text())
    count = summary["calls"]
    require(
        count > 0 and len(list(episode.glob("call_*.npz"))) == count,
        "Policy call count differs from summary.json or the episode has no calls.",
    )
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=avg_frame_rate,nb_read_frames,width,height",
            "-of",
            "json",
            str(episode / "paired.mp4"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    require(
        probe.returncode == 0 and not probe.stderr.strip(),
        f"ffprobe reported a decoding error: {probe.stderr.strip()}",
    )
    streams = json.loads(probe.stdout)["streams"]
    require(len(streams) == 1, "Expected one selected video stream.")
    stream = streams[0]
    fps = Fraction(stream["avg_frame_rate"])
    require(
        fps > 0 and fps == Fraction(str(summary["fps"])),
        "Video frame rate differs from summary.json.",
    )
    tick = proposed_total = 0
    last_image = last_joint = None
    for call in range(count):
        path = episode / f"call_{call:03d}.npz"
        with np.load(path, allow_pickle=False) as a:

            def check(condition, message):
                require(condition, f"{path.name}: {message}")

            rows = a["executed_row"]
            n = len(rows)
            poses, grips = a["proposed_pose"], a["proposed_grip"]
            proposed = len(poses)
            check(
                poses.shape == (proposed, 12) and grips.size == proposed,
                "Invalid proposed command shapes.",
            )
            check(
                0 < n <= proposed and (call == count - 1 or n == proposed),
                "Invalid executed command count.",
            )
            check(
                np.array_equal(rows, np.arange(n)),
                "Executed rows must be a contiguous prefix starting at zero.",
            )
            ticks = np.arange(tick, tick + n)
            check(
                np.array_equal(a["pre_step_tick"], ticks),
                "Pre-step tick sequence is discontinuous.",
            )
            check(
                np.array_equal(a["post_step_tick"], ticks + 1),
                "Post-step tick sequence is discontinuous.",
            )
            pre, post, pred = (
                a["observed_exterior"],
                a["post_step_exterior"],
                a["predicted_exterior"],
            )
            check(
                pre.ndim == 4
                and pre.shape[0] == n
                and pre.shape[-1] == 3
                and pre.shape == post.shape == pred.shape,
                "Expected one aligned pair of RGB frames per executed row.",
            )
            check(
                pre.dtype == post.dtype == pred.dtype == np.uint8,
                "Expected uint8 RGB frames.",
            )
            check(
                stream["width"] == 2 * pre.shape[2]
                and stream["height"] == pre.shape[1],
                "Video dimensions disagree with the saved panels.",
            )
            start, end = a["joint_target_start"], a["joint_target_end"]
            check(
                start.shape == end.shape == (n, 7),
                "Expected seven joint targets per executed row.",
            )
            check(
                np.array_equal(post[:-1], pre[1:]),
                "Image continuity failed within the call.",
            )
            check(
                np.array_equal(end[:-1], start[1:]),
                "Joint-target continuity failed within the call.",
            )
            if last_image is not None:
                check(
                    np.array_equal(last_image, pre[0]),
                    "Image continuity failed across policy calls.",
                )
                check(
                    np.array_equal(last_joint, start[0]),
                    "Joint-target continuity failed across policy calls.",
                )
            commanded = grips.reshape(-1)[:n]
            applied = a["applied_grip"]
            finite = np.isfinite(commanded)
            check(
                applied.shape == (n,)
                and np.array_equal(applied[finite], np.clip(commanded[finite], 0, 1)),
                "Applied gripper command differs from the clipped proposal.",
            )
            for field, shape in {
                "post_step_pose": (n, 7),
                "post_step_grip": (n,),
                "post_step_cube_xyz": (n, 3),
                "ik_miss": (n,),
            }.items():
                check(a[field].shape == shape, f"Invalid shape for {field}.")
            last_image, last_joint = post[-1].copy(), end[-1].copy()
            proposed_total += proposed
            tick += n
    require(
        tick
        == int(stream["nb_read_frames"])
        == summary["frames"]
        == summary["simulator"]["ticks"],
        "Executed command, decoded frame and simulator tick counts disagree.",
    )
    return dict(
        calls=count,
        proposed_commands=proposed_total,
        executed_commands=tick,
        frames=tick,
        fps=float(fps),
        prompt=summary["prompt"],
        success=summary["simulator"]["success"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "episode",
        type=Path,
        help="Directory containing summary.json, paired.mp4 and call archives.",
    )
    args = parser.parse_args()
    try:
        print(json.dumps(verify(args.episode), indent=2))
    except (ValueError, OSError, KeyError, BadZipFile, ZeroDivisionError) as error:
        parser.exit(1, f"Verification failed: {error}\n")


if __name__ == "__main__":
    main()
