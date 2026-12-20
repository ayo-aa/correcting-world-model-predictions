"""Check the frozen model bytes against the download metadata without copying them.

The sequential pass also lets active processes on the same host reuse the
kernel's file cache during inference. No repository files or weights change.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import re
import time


def describe(path):
    side = path.parent/".cache"/"huggingface"/"download"/(path.name+".metadata")
    rev, checksum, *_ = side.read_text().splitlines()
    if not re.fullmatch("[a-f0-9]{40}", rev) or not re.fullmatch("[a-f0-9]{64}", checksum):
        raise ValueError(f"Missing revision or SHA256 for {path.name}")
    return path, rev, checksum, path.stat().st_size


def verify(item):
    path, rev, wanted, n = item
    h = hashlib.sha256()
    t = time.monotonic()
    total = 0
    with path.open("rb", buffering=0) as f:
        while block := f.read(4*1024**2):
            h.update(block)
            total += len(block)
    if total != n or h.hexdigest() != wanted:
        raise ValueError(f"Weight mismatch: {path.name}")
    print("Verified", path.name, n, rev, wanted, round(time.monotonic()-t, 1), flush=True)
    return total


def main(directory, workers):
    paths = [*sorted((directory/"Qwen3.5-2B").glob("*.safetensors")), directory/"wan"/"Wan2.2_VAE.pth",
             *sorted((directory/"praxis-1-droid").glob("*.safetensors"))]
    if len(paths) != 19 or workers not in (1, 2, 3):
        raise ValueError("Unexpected model layout or invalid concurrency")
    items = [describe(p) for p in paths]
    assert len({r[1] for r in items[2:]}) == 1
    print("Starting", len(items), "files", sum(i[3] for i in items), "bytes", flush=True)
    with ThreadPoolExecutor(workers) as pool:
        sizes = list(pool.map(verify, items))
    print("Matched", len(sizes), "weights", sum(sizes), "bytes", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    main(a.directory, a.workers)
