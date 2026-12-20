"""Test smaller changes around an unfinished movement using exact replay.

The first 18 alternatives cross three grip offsets and six arm directions.
The last four modify only finger closure or the timing of the finger plan.
Restore and check the same simulator states as the larger interventions.
The labels from this experiment are reserved for evaluation.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

import partial_execution as replay
from partial_execution import H, sha, SETTINGS_SHA

DIRECTIONS = np.repeat(np.eye(3), 2, axis=0)*np.tile([[1.], [-1.]], (3, 1))
MM = 6.
ADJUST = .10
SHIFT = 2
GRID = ((0, 0),) + tuple((g, a) for g in (0, -1, 1) for a in range(1, 7)) + (
    (-1, 0), (1, 0), (-2, 0), (2, 0))
TIMES = np.arange(H)
R = np.clip(TIMES/6., 0., 1.)
RAMP = 10.*R**3-15.*R**4+6.*R**5


def schedule(cmd):
    if cmd.shape != (H, 13) or not np.isfinite(cmd).all():
        raise ValueError("Require a 12-step proposal")
    pose = np.repeat(cmd[None, :, :12], len(GRID), axis=0)
    grip = np.repeat(cmd[None, :, 12], len(GRID), axis=0).astype(float)
    for i, (g, axis) in enumerate(GRID):
        if axis:
            pose[i, :, :3] += .001*MM*DIRECTIONS[axis-1]*RAMP[:, None]
        if g in (-1, 1):
            grip[i] = np.clip(np.clip(grip[0], 0., 1.)+g*ADJUST, 0., 1.)
        if g in (-2, 2):
            j = np.clip(TIMES+int(np.sign(g))*SHIFT, 0, H-1)
            grip[i] = grip[0, j]
    np.testing.assert_array_equal(pose[0], cmd[:, :12])
    np.testing.assert_array_equal(grip[0], cmd[:, 12])
    return pose, grip


def freeze(out):
    base, sampling = replay.freeze(out/"reference")
    spec = dict(original=base, code=sha(__file__), mm=MM, shift=SHIFT, grip=ADJUST,
                ramp=RAMP.tolist(), actions=GRID, axes=DIRECTIONS.tolist(), time=H,
                source="Use eight development and sixteen evaluation recordings. Exclude all training tapes.",
                held="Use alternative proposals in the independent task suite.",
                first="Error of paired differences when grip changes by 0.10 around the proposed sequence.",
                second="Arm differences for a 6 mm shift, grip offset alone and two control steps of grip timing.",
                choices="Include the unchanged proposal. Report its performance separately.",
                training="Learn only from previous experiments. Do not use these outcomes as training labels.")
    content = json.dumps(spec, indent=2, sort_keys=True)+"\n"
    doc = out/"plan.json"
    if not doc.exists():
        doc.write_text(content)
    if doc.read_text() != content:
        raise ValueError("Changed the comparison")
    return sha(doc), sampling


def trial(job):
    # Each process owns one replay at a time. Keep all original state checks.
    with patch.object(replay, "GRID", GRID), patch.object(replay, "schedule_after", schedule):
        return replay.episode(job)


def run(root, dest, kind, workers):
    settings = root/"runs/option-b-capture-v2/settings.json"
    if sha(settings) != SETTINGS_SHA:
        raise ValueError("Unknown simulation settings")
    if os.environ.get("SLURM_JOB_GPUS") or not 0 < workers <= int(os.environ["SLURM_CPUS_PER_TASK"]):
        raise ValueError("Use a CPU allocation")
    config = json.loads(settings.read_text())["config"]
    folder = root/"runs"/("experience-tapes-v1" if kind == "archive" else "experience-cross-v1")
    digest, sample = freeze(dest/kind)
    files = sorted(folder.glob("*.npz"))
    if kind == "archive":
        files = [p for p in files if not 2100 <= int(p.stem.split("-")[1]) < 2200]
        assert len(files) == 24
        for p in files:
            with np.load(p, allow_pickle=False) as f:
                assert json.loads(str(f["info"]))["split"] in ("pilot", "eval")
    if not files:
        raise ValueError("Missing source data")
    jobs = [(p, dest/kind/p.name, config, kind, digest, sample) for p in files]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for j, row in enumerate(pool.map(trial, jobs), 1):
            print(j, *row, flush=True)
    print("Verified", len(files), digest)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("kind", choices=("archive", "cross"))
    ap.add_argument("--workers", default=3, type=int)
    a = ap.parse_args()
    run(a.root, a.out, a.kind, a.workers)
