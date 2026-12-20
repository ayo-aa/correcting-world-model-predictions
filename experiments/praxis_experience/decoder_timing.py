"""Measure CPU decoding time and image variation on one archived clip.

The standard implementation runs first on tensors with the channels-last
storage layout and then with the original weights. A separate bfloat16 mode
is a numerical sensitivity test. The model weights stay frozen.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import argparse
import json
import os
import tempfile
import time

import numpy as np

from cpu_praxis import configure, log


@contextmanager
def precision(force_bf16):
    """Choose the CPU arithmetic used in the optional decoder benchmark."""
    import torch
    old = torch.autocast
    def select(kind, dtype=None, **kw):
        if force_bf16 and kind == "cpu" and dtype == torch.float16:
            dtype = torch.bfloat16
        return old(kind, dtype=dtype, **kw)
    with patch.object(torch, "autocast", select):
        yield


def layout(vae, change):
    import torch
    mode = torch.channels_last_3d if change else torch.contiguous_format
    with torch.no_grad():
        for layer in vae.decoder.modules():
            if isinstance(layer, torch.nn.Conv3d):
                layer.to(memory_format=mode)


def run(root, out, size):
    if os.environ.get("SLURM_JOB_GPUS"):
        raise ValueError("CPU jobs only")
    import torch
    from praxis.vae import Autoencoder
    src = root/"runs/option-b-capture-v2/peg_in_hole_6mm-2000/call_000.npz"
    with np.load(src, allow_pickle=False) as f:
        sample = f["observed_canvas"][:size].copy()
    frames = torch.from_numpy(sample).permute(3, 0, 1, 2).unsqueeze(0).contiguous()
    assert frames.shape == (1, 3, size, 224, 832)
    vae = Autoencoder.from_pretrained(root/"models/wan/Wan2.2_VAE.pth", device="cpu",
                                     decoder_impl="reference")
    log("Loaded decoder", size)
    with torch.inference_mode():
        x = vae.encode_eager(frames)
        log("Encoded", x.shape)
        out.mkdir(parents=True, exist_ok=True)
        values, table = {}, {}
        for mode, channels, bf16 in (("channels_bf16", True, True), ("channels", True, False),
                                     ("standard", False, False)):
            layout(vae, channels)
            obs = []
            def timer(module, args, ret):
                obs.append(time.monotonic())
                log(mode, "decoder frames", len(obs)-1, round(obs[-1]-obs[-2], 2))
            hook = vae.decoder.register_forward_hook(timer)
            obs.append(time.monotonic())
            with precision(bf16):
                decoded = vae.decode(x).permute(0, 2, 3, 1).contiguous().cpu().numpy()
            hook.remove()
            assert decoded.shape == sample.shape
            log(mode, "full seconds", round(time.monotonic()-obs[0], 2))
            values[mode] = decoded.copy()
            stats = {}
            for prev, y in values.items():
                gap = np.abs(decoded.astype(np.int16)-y)
                stats[prev] = dict(mean=float(gap.mean()), max=int(gap.max()),
                                   different=float((gap > 0).mean()))
            log(mode, stats)
            table[mode] = dict(seconds=np.diff(obs).tolist(), errors=stats)
            (out/"timings.json").write_text(json.dumps(table, indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--size", type=int, choices=(5, 9, 13, 17, 21), default=5)
    args = p.parse_args()
    with tempfile.TemporaryDirectory(prefix="px-timing-", dir="/tmp") as cache:
        configure(Path(cache), int(os.environ["SLURM_CPUS_PER_TASK"]))
        run(args.root, args.destination, args.size)
