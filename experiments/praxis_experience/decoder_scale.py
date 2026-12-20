"""Measure loss-scale sensitivity on fixed Praxis latents and one fixed RGB derivative."""
import json
import os
from pathlib import Path
import numpy as np
import torch
from nndl_research.correction.native import decode_native_rgb
from nndl_research.tracking import load_frozen_cotracker
from praxis.vae import Autoencoder


def check(record, vae, tracker):
    with np.load(record / "arrays.npz", allow_pickle=False) as z:
        z0, before, query, truth, pixels, mask = [
            torch.from_numpy(z[k]).cuda() for k in ("replay_expected_latent", "history_exterior_rgb",
                "query_xy_px", "target_xy_px", "forecast_rgb", "executed_visible")]
    n, h, w, _ = pixels.shape
    assert n == len(truth) and mask.all()
    latent = z0.float().requires_grad_(True)
    rgb = decode_native_rgb(vae, latent, [], action_rows=n, commands=n)[:, :, :, :w]
    assert torch.equal((rgb.detach()*255).byte().permute(0, 2, 3, 1), pixels)
    xy = tracker(before[-1].permute(2, 0, 1).float()/255, rgb, query.float())
    norm = xy.new_tensor([w-1, h-1])
    loss = torch.nn.functional.smooth_l1_loss(xy.float()/norm, truth.float()/norm)
    upstream, = torch.autograd.grad(loss, rgb)
    derivatives = {}
    for scale in (1, 16384, 65536, 262144):
        g, = torch.autograd.grad(rgb, latent, upstream * scale, retain_graph=True)
        derivatives[scale] = g.flatten().double()/scale
    reference = derivatives[65536]
    ans = {}
    for scale, g in derivatives.items():
        ans[scale] = dict(norm=float(g.norm()), nonzero=int(g.count_nonzero()),
                          finite=bool(torch.isfinite(g).all()),
                          relative_difference=float((g-reference).norm()/reference.norm()),
                          cosine=float(torch.nn.functional.cosine_similarity(g, reference, dim=0)) if g.norm() else None)
    return dict(loss=float(loss.detach()), scales=ans, tracks=xy.detach().cpu().tolist(),
                exact_replay=True, max_memory=torch.cuda.max_memory_allocated())


def main():
    root = Path(os.environ["NNDL_ROOT"])
    output = root / "runs" / ("decoder-scale-"+os.environ["SLURM_JOB_ID"])
    output.mkdir()
    vae = Autoencoder.from_pretrained(root/"models/wan/Wan2.2_VAE.pth",device="cuda",decoder_impl="reference")
    vae.nndl_checkpoint_decoder = True
    src = root/"models/cotracker3"
    tracker = load_frozen_cotracker(src/"source",src/"scaled_offline.pth",device="cuda")
    for name in ("0000/lift","0000/push","probe"):
        data = check(root/"runs/praxis-split-14537411/work"/name/"raw", vae, tracker)
        print(name, data["loss"], data["scales"], flush=True)
        (output / (name.split("/")[-1]+".json")).write_text(json.dumps(data, allow_nan=False))


if __name__=="__main__":
    main()
