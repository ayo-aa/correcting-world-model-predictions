"""Separate arm amplitude from finger amplitude using the two missing cells.

The 6 mm and 12 mm arm paths must each be reproduced exactly. Test full
opening and closure on the 6 mm path and gentle finger adjustments on the
12 mm path. Match the initial state to both earlier simulation series.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

import gentle_motion as small
import partial_execution as replay
from partial_execution import H, sha, SETTINGS_SHA

GRID = ((0, 0),)+tuple((k, d) for k in (-6, 6, -12, 12) for d in range(1, 7))


def schedule(cmd):
    with patch.object(replay, "GRID", ORIGINAL_GRID):
        u, g = replay_schedule(cmd)
    b, f = small.schedule(cmd)
    np.testing.assert_array_equal(u[0], b[0])
    np.testing.assert_array_equal(g[0], f[0])
    arm = np.concatenate([u[:1], b[1:7], b[1:7], u[1:7], u[1:7]])
    grip = np.concatenate([g[:1], g[13:19], g[19:25], f[7:13], f[13:19]])
    return arm, grip


ORIGINAL_GRID = replay.GRID
replay_schedule = replay.schedule_after


def freeze(out):
    base, sampling = replay.freeze(out/"reference")
    cfg = dict(plan=base, code=sha(__file__), small=sha(small.__file__), grid=GRID,
               test="Exchange arm paths between the two grip comparisons on identical initial states.",
               primary="Signed displacement contrast error between two finger settings.",
               secondary="Estimate arm and grip effects separately at 6 and 12 mm with both grip ranges.",
               intention="Test whether the arm path or the finger change explains the shift in prediction gain.",
               limits="Exploratory comparison designed after inspecting the two original treatment combinations.")
    text = json.dumps(cfg, indent=2, sort_keys=True)+"\n"
    p = out/"isolate.json"
    if not p.exists():
        p.write_text(text)
    if p.read_text() != text:
        raise ValueError("Changed control design")
    return sha(p), sampling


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
