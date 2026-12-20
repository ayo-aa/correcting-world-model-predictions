"""Compare re-encoded H100 forecasts with observations in the frozen Praxis VAE.

The archive contains decoded video. Both clips go through the same encoder
from an empty temporal cache. Each clip has one initial frame and four
more latent time points. Drop the first time point from the primary score.
Measure the numerical impact of CPU bfloat16 on two independent clips.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np

from cpu_praxis import configure, log
from decoder_timing import precision
from reliability_capture import PIXELS, TIMES, pool, sha

FRAMES = 17
STARTS = (0, 21, 45)
SHAPE = (1, 192, 5, 7, 26)
MEASURES = ("loss", "persistence", "movement")


def clips(f, reference, j):
    start = STARTS[j]
    observed = f["observed_canvas"][:FRAMES]
    forecast = f["predicted_canvas"][:FRAMES]
    for x in (observed, forecast):
        if x.dtype != np.uint8 or x.shape != (FRAMES,)+PIXELS:
            raise ValueError("Require a complete video clip")
    np.testing.assert_array_equal(f["observed_tick"][:FRAMES], start+np.arange(FRAMES))
    np.testing.assert_array_equal([f["seed"], start, j],
                                  [reference["seed"][j], reference["tick"][j], reference["call"][j]])
    np.testing.assert_array_equal(pool(observed[0]), reference["now"][j])
    np.testing.assert_array_equal(pool(observed[list(TIMES)]), reference["before"][j])
    np.testing.assert_array_equal(pool(forecast[list(TIMES)]), reference["guess"][j])
    return observed, forecast, np.repeat(observed[:1], FRAMES, axis=0)


def mse(x, y):
    if x.shape != SHAPE or y.shape != x.shape:
        raise ValueError("Check the latent shape")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Nonfinite latent")
    return np.square(x.astype(float)-y).mean((0, 1, 3, 4))


def measure(x):
    obs, pred, constant = x
    return np.stack([mse(a, b) for a, b in ((obs, pred), (obs, constant), (pred, constant))])


def encode(vae, x, bf16):
    import torch
    frames = torch.from_numpy(x).permute(3, 0, 1, 2).unsqueeze(0).contiguous()
    with torch.inference_mode(), precision(bf16):
        return vae.encode_eager(frames).float().numpy()


def run(root, out, end, shards, shard):
    if os.getenv("SLURM_JOB_GPUS") or not 0 <= shard < shards:
        raise ValueError("Specify a valid CPU job")
    src = root/"runs/option-b-capture-v2"
    files = sorted((root/"runs/experience-reliability-v1").glob("*.npz"),
                   key=lambda f: (int(f.stem.split("-")[-1]), f.name))
    if len(files) != 88:
        raise ValueError("Require all audited RGB inputs")
    out.mkdir(exist_ok=True, parents=True)
    code = sha(__file__)
    for dep in ("cpu_praxis.py", "decoder_timing.py", "reliability_capture.py"):
        code += sha(Path(__file__).with_name(dep))
    signature = hashlib.sha256(code.encode()).hexdigest()
    todo = []
    for file in files[shard::shards]:
        dest = out/file.name
        if dest.exists():
            with np.load(dest, allow_pickle=False) as f:
                if str(f["code"]) != signature or str(f["parent"]) != sha(file):
                    raise ValueError("Incompatible continuation")
        else:
            todo.append(file)
    if not todo:
        return
    import torch
    from praxis.vae import Autoencoder
    vae = Autoencoder.from_pretrained(root/"models/wan/Wan2.2_VAE.pth", device="cpu",
                                     decoder_impl="reference")
    log("Loaded VAE", torch.__version__, "clips", len(todo)*3, "signature", signature)
    for i, file in enumerate(todo):
        if time.time()+390. > end:
            log("Resume at", file.name)
            return
        if shutil.disk_usage(out).free < 3*1024**3:
            raise OSError("Insufficient free space")
        rows, controls = [], []
        with np.load(file, allow_pickle=False) as ref:
            meta = json.loads(str(ref["info"]))
            for j in range(len(STARTS)):
                t = time.monotonic()
                with np.load(src/file.stem/f"call_{j:03d}.npz", allow_pickle=False) as f:
                    videos = clips(f, ref, j)
                enc = [encode(vae, x, True) for x in videos]
                scores = measure(enc)
                rows.append(scores)
                log("Encoded", file.name, j, "seconds", round(time.monotonic()-t, 2))
                if i < 2 and j == 0:
                    reference = [encode(vae, x, False) for x in videos]
                    check = np.stack([mse(x, y) for x, y in zip(enc, reference, strict=True)])
                    controls.append(np.stack((measure(reference), check)))
                    log("Float16 check", scores[:, 1:].mean(-1), controls[-1][:, :, 1:].mean(-1))
        dest = out/file.name
        tmp = dest.with_suffix("."+os.environ["SLURM_JOB_ID"]+".partial")
        with tmp.open("xb") as f:
            np.savez_compressed(f, name=meta["name"], code=signature, parent=sha(file),
                                starts=STARTS, score=rows, methods=MEASURES, controls=controls,
                                job=os.environ["SLURM_JOB_ID"], threads=torch.get_num_threads())
        if dest.exists():
            raise FileExistsError(dest)
        tmp.replace(dest)
        log(i+1, "of", len(todo), file.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    a = p.parse_args()
    with tempfile.TemporaryDirectory(prefix="px-enc-", dir="/tmp") as scratch:
        os.environ["TORCH_COMPILE_DISABLE"] = "1"
        configure(Path(scratch), int(os.environ["SLURM_CPUS_PER_TASK"]))
        run(a.root, a.out, int(os.environ["SLURM_JOB_END_TIME"])-60, a.shards, a.shard)
