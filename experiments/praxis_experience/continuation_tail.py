"""Run an optional second CPU allocation on the tail of the same archive.

The ordinary job traverses the archive in ascending order on two workers.
This job works backward from the end. Stop before reaching the active pair.
Both allocations check the same protocol and write one atomic file per episode.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

from partial_execution import episode, freeze, sha, SETTINGS_SHA


def groups(source, output, workers, first):
    files = sorted(source.glob("*.npz"), key=lambda f: (int(f.stem.split("-")[1]), f.name))
    if len(files) != 88 or not 1 <= workers <= 8 or not 12 <= first < len(files):
        raise ValueError("Check episode count and worker allocation")
    for end in range(len(files), first, -workers):
        start = max(first, end-workers)
        missing = [x for x in files[start:end] if not (output/x.name).exists()]
        if not missing:
            continue
        # Keep at least 12 complete episodes between the two active batches.
        completed = [i for i, x in enumerate(files[:start]) if (output/x.name).exists()]
        if completed and start-max(completed) <= 12:
            return
        yield missing


def run(root, out, workers, first):
    settings = root/"runs"/"option-b-capture-v2"/"settings.json"
    if sha(settings) != SETTINGS_SHA or os.environ.get("SLURM_JOB_GPUS"):
        raise ValueError("Check the simulator settings and CPU allocation")
    if workers > int(os.environ.get("SLURM_CPUS_PER_TASK", workers)):
        raise ValueError("Insufficient CPUs")
    folder = root/"runs"/"experience-tapes-v1"
    dest = out/"archive"
    if not (dest/"protocol.json").is_file():
        raise ValueError("Launch the main archive job first")
    digest, sample = freeze(dest)
    cfg = json.loads(settings.read_text())["config"]
    print("Protocol", digest, flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for files in groups(folder, dest, workers, first):
            jobs = [(p, dest/p.name, cfg, "archive", digest, sample) for p in files]
            for item in pool.map(episode, jobs):
                print(*item, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--first", type=int, default=48)
    a = parser.parse_args()
    run(a.root, a.output, a.workers, a.first)
