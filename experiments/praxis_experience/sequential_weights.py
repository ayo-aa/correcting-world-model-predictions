"""Read the original Praxis checkpoint sequentially and verify its contents.

The regular CPU loader maps a file on shared storage. GPU copies can then
induce many small reads. Stage each file in a process-owned Linux memory
file and pass that file to the original loader. The kernel frees each
copy after the last tensor is released, including on job termination.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import mmap
import os
import runpy
import sys
import time
from unittest.mock import patch

BLOCK = 8 * 1024**2
START = time.monotonic()


def log(*args):
    print("Staging", round(time.monotonic()-START, 2), *args, flush=True)


def manifest(path):
    names = set(json.loads((path/"model.safetensors.index.json").read_text())["weight_map"].values())
    entries = {}
    for line in (path/"SHA256SUMS").read_text().splitlines():
        checksum, file = line.split()
        if file in entries or Path(file).name != file or len(bytes.fromhex(checksum)) != 32:
            raise ValueError("Unexpected shard or checksum")
        entries[file] = checksum
    if not names or not names.issubset(entries):
        raise ValueError("The manifest must contain each shard in the index")
    return {path/f: entries[f] for f in names}


def read_verified(source, target, expected, block=BLOCK):
    if block <= 0 or not len(target):
        raise ValueError("Invalid file or read size")
    digest = hashlib.sha256()
    with memoryview(target) as view:
        offset = 0
        while offset < len(view):
            count = source.readinto(view[offset:offset+block])
            if not count:
                raise OSError("Checkpoint ended early")
            digest.update(view[offset:offset+count])
            offset += count
        if source.read(1) or digest.hexdigest() != expected:
            raise ValueError("Checkpoint hash or size mismatch")


@contextmanager
def local_file(path, expected):
    size = path.stat().st_size
    descriptor = os.memfd_create("nndl-"+path.name, flags=os.MFD_CLOEXEC)
    try:
        os.ftruncate(descriptor, size)
        with path.open("rb", buffering=0) as stream, mmap.mmap(descriptor, size) as buf:
            os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_SEQUENTIAL)
            read_verified(stream, buf, expected)
        yield Path("/proc/self/fd")/str(descriptor)
    finally:
        os.close(descriptor)


@contextmanager
def stage(folder, workers=3):
    from praxis import checkpoint as ck
    original = ck._read_shard
    files = manifest(folder)
    if len(files) != 17 or not 53e9 < sum(k.stat().st_size for k in files) < 56e9:
        raise ValueError("Use the complete Praxis 1 DROID checkpoint")
    def load(path, names, wanted, device, cut):
        if path not in files or str(device) != "cpu":
            return original(path, names, wanted, device, cut)
        t = time.monotonic()
        with local_file(path, files[path]) as source:
            data = original(source, names, wanted, device, cut)
        log("verified", path.name, len(data), "tensors", round(time.monotonic()-t, 2), "s")
        return data
    with patch.object(ck, "_read_shard", load), patch.dict(os.environ, PRAXIS_LOAD_WORKERS=str(workers)):
        yield


def qualify(folder):
    import gc
    import torch
    from praxis import checkpoint as ck
    with stage(folder):
        result = ck.load_state_dict_from_dir(folder, device="cpu")
    gc.collect()
    if set(result) != set(ck.weight_map(folder)):
        raise ValueError("Unexpected tensor inventory")
    from safetensors import safe_open
    groups = {}
    for k, f in ck.weight_map(folder).items():
        groups.setdefault(f, []).append(k)
    # Check tiny slices and metadata independently after all descriptors close.
    for name, keys in groups.items():
        with safe_open(str(folder/name), framework="pt") as f:
            if set(f.keys()) != set(keys):
                raise ValueError("File and index disagree")
            for k in keys:
                if list(result[k].shape) != f.get_slice(k).get_shape():
                    raise ValueError(k)
            check = max(keys, key=lambda k: result[k].numel())
            a, b = result[check].flatten(), f.get_tensor(check).flatten()
            index = torch.tensor([0, a.numel()//2, a.numel()-1])
            torch.testing.assert_close(a[index], b[index], rtol=0., atol=0., check_dtype=True)
    from resource import getrusage, RUSAGE_SELF
    log("validated", len(result), "tensors", sum(t.nbytes for t in result.values()),
        "bytes", round(getrusage(RUSAGE_SELF).ru_maxrss/1024**2, 2), "GiB max RSS")


if __name__ == "__main__":
    folder = Path(os.environ["NNDL_ROOT"])/"models/praxis-1-droid"
    if sys.argv[1:] == ["--qualify"]:
        qualify(folder)
    else:
        runner = Path(__file__).with_name("breadth.py")
        with stage(folder):
            runpy.run_path(str(runner), run_name="__main__")
