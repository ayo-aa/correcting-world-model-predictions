"""Measure the camera response six ticks after the change of command.

The original tape drives the first nine ticks. Each alternative branches at
that moment. The renderer observes the camera before the intervention and at
tick fifteen. Only the original branch advances to the next decision.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np

import continuation_sensors as sensors
from continuation_sensors import compress, observe, prepare, restore, snap
from partial_execution import CUT, H, GRID, freeze, history, schedule_after, sha, split

AHEAD = 6


def protocol(folder):
    folder.mkdir(exist_ok=True, parents=True)
    source, _ = freeze(folder/"reference")
    files = (*sensors.CODES, "midpoint_sensors.py")
    settings = dict(reference=source, code={f: sha(Path(__file__).with_name(f)) for f in files},
                    actions=GRID, steps=(CUT, CUT + AHEAD), fields=sensors.FIELDS, profiles=sensors.PROFILES,
                    split="Training episodes only. The learner sees its assigned continuation.",
                    order="One initial reading, followed by the 25 actions in their original order.")
    content = json.dumps(settings, indent=2, sort_keys=True)+"\n"
    path = folder/"midpoint.json"
    if not path.exists():
        buf = path.with_suffix(f".{os.environ.get('SLURM_JOB_ID','local')}.partial")
        buf.write_text(content)
        buf.replace(path)
    if path.read_text() != content:
        raise ValueError("Changed camera collection procedure")
    return sha(path), source


def capture(env, renderer, ref, tape, read=observe, encode=compress):
    info = json.loads(str(tape["info"]))
    if info["split"] != "train" or info["scene"] != int(ref["scene"]):
        raise ValueError("Expected the matching training scene")
    serial = iter(range(len(ref["tick"])))
    def record(sim, cmd, body, lookup, verify):
        i = next(serial)
        snapshot = snap(sim)
        assert sim.tick_count == ref["tick"][i]
        assert split.digest(snapshot[0]) == ref["initial"][i]
        poses, grips = schedule_after(cmd)
        frames = [read(sim, renderer)] + [None]*len(GRID)
        measured = np.empty((len(GRID), 4))
        for a in (*range(1, len(GRID)), 0):
            restore(sim, snapshot)
            for t in range(1, 1+(AHEAD if a else H)):
                obs = sim.step(poses[a,t-1], float(grips[a,t-1]))
                np.testing.assert_array_equal(sim.data.xpos[body], ref["positions"][i,a,t])
                assert obs.status.failed == ref["events"][i,a,t,0]
                if not a:
                    verify(t, obs)
                if t == AHEAD:
                    frames[1+a] = read(sim, renderer)
                    measured[a,:3], measured[a,3] = obs.ee_pose[:3], obs.grip
        np.testing.assert_array_equal(measured, ref["outcome"][i,:,AHEAD-1])
        tracks = encode(frames)
        if np.array_equal(grips[1,:AHEAD], grips[7,:AHEAD]):
            np.testing.assert_array_equal(tracks[2:8], tracks[8:14])
        return dict(camera=tracks, reached=measured)
    with patch("partial_execution.branch", record):
        names, rows = history(env, tape, info)
    np.testing.assert_array_equal(names, ref["objects"])
    data = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    for k in ("call", "tick", "cell"):
        np.testing.assert_array_equal(data[k], ref[k])
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("stride", type=int)
    p.add_argument("offset", type=int)
    a = p.parse_args()
    cores = int(os.environ["SLURM_CPUS_PER_TASK"])
    if cores < 2 or os.environ.get("SLURM_JOB_GPUS") or not 0 <= a.offset < a.stride:
        raise ValueError("Use a valid CPU assignment")
    with tempfile.TemporaryDirectory(prefix="midpoint-", dir="/tmp") as temp:
        prepare(Path(temp), min(4, cores))
        with patch.object(sensors, "capture", capture), patch.object(sensors, "protocol", protocol):
            sensors.run(a.root, a.dest, ["train"], a.stride, a.offset, None)


if __name__ == "__main__":
    main()
