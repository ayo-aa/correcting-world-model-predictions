"""Compare identical motion forecasters with and without generator feedback.

Both arms train a discriminator on matched real and detached generated paths.
Only the adversarial arm uses the resulting signal in the generator update.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from adversarial_contact import (MotionDiscriminator, discriminator_loss, generator_loss,
                                 path_noise)
from collect_response import sha
from contact_model import SurfaceMotion, combined, metrics, target
from contact_results import tensors
from fit_contact import TRAIN_SEEDS, partitions, sample, version as contact_version

VARIANTS = ("supervised", "adversarial")
JITTER_MM = .5
WARMUP = 200
FULL_WEIGHT_AT = 500
MAX_WEIGHT = .01


def weight(variant, step):
    """Let the generator learn basic motion while D warms up, then ramp linearly."""
    if variant == "supervised":
        return 0.
    if variant != "adversarial":
        raise ValueError(variant)
    return MAX_WEIGHT * min(1., max(0., (step - WARMUP) / (FULL_WEIGHT_AT - WARMUP)))


@torch.inference_mode()
def validate(g, d, data):
    """Average the six actions per decision, then decisions per layout, then layouts."""
    g.eval()
    d.eval()
    scenes = data["scene"]
    n_actions = data["requested"].shape[1]
    assert n_actions == 6
    blocks = []
    for rows in torch.arange(len(scenes), device=scenes.device).split(16):
        idx = rows.repeat_interleave(n_actions)
        action = torch.arange(n_actions, device=scenes.device).repeat(len(rows))
        x, _, obj, _ = target(data, idx, action)
        out = g(x)
        motion = metrics(out, obj, x[4])
        # Deterministic, clean paths. Class ties receive half credit.
        real = .5 + .5 * d(x, obj).sign().mean(1)
        fake = .5 - .5 * d(x, combined(out)).sign().mean(1)
        accuracy = torch.stack((.5 * (real + fake), real, fake), 1)
        v = torch.cat((motion, accuracy), 1)
        blocks.append(v.reshape(len(rows), n_actions, -1).mean(1))
    values = torch.cat(blocks)
    if not torch.isfinite(values).all():
        raise FloatingPointError("Nonfinite validation metrics")
    macro = torch.stack([values[scenes == s].mean(0) for s in torch.unique(scenes)]).mean(0)
    columns = ("signal_mm", "contrast_mm", "path_mm", "effect_mse", "predicted_mm",
               "disc_accuracy", "disc_real", "disc_fake")
    result = dict(zip(columns, macro.cpu().tolist(), strict=True))
    g.train()
    d.train()
    return dict(score=result["path_mm"], **result)


def initial_digest(*models):
    h = hashlib.sha256()
    for model in models:
        for name, tensor in model.state_dict().items():
            h.update(name.encode())
            h.update(tensor.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def fit(root, variant, seed, training, validation, meta, params):
    folder = root / f"{variant}-{seed}"
    folder.mkdir(exist_ok=False)
    torch.manual_seed(seed)
    device = params.device
    g = SurfaceMotion().to(device)
    d = MotionDiscriminator().to(device)
    initial = initial_digest(g, d)
    jitter = torch.Generator(device=device).manual_seed(seed + 172)
    examples, actions = sample(meta, seed, params.steps, params.batch, device)
    draws = hashlib.sha256(examples.cpu().numpy().tobytes() + actions.cpu().numpy().tobytes()).hexdigest()
    opt_g, opt_d = [torch.optim.AdamW(m.parameters(), lr=.002, weight_decay=.001) for m in (g, d)]
    decay_g, decay_d = [torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=params.steps, eta_min=.00006) for opt in (opt_g, opt_d)]

    def save(name, step):
        torch.save(dict(weights=g.state_dict(), discriminator=d.state_dict(), seed=seed,
                        step=step, variant=variant), folder / name)

    best, best_at = np.inf, None
    rows = []
    start = time.monotonic()
    for step in range(params.steps + 1):
        strength = weight(variant, step)
        if step:
            x, _, obj, touch = target(training, examples[step-1], actions[step-1])
            noise = path_noise(obj, max_mm=JITTER_MM, generator=jitter)
            opt_g.zero_grad(set_to_none=True)
            out = g(x)
            opt_d.zero_grad(set_to_none=True)
            loss_d = discriminator_loss(d, x, obj, out, noise=noise)
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(d.parameters(), 1., error_if_nonfinite=True)
            opt_d.step()
            decay_d.step()
            # The second discriminator forward uses its updated, detached weights.
            total, supervised, adversarial = generator_loss(
                out, x, obj, touch, d, adversarial_weight=strength, contrast_weight=0., noise=noise)
            total.backward()
            torch.nn.utils.clip_grad_norm_(g.parameters(), 1., error_if_nonfinite=True)
            opt_g.step()
            decay_g.step()
        if step % params.interval == 0 or step == params.steps:
            values = validate(g, d, validation)
            row = dict(step=step, seconds=time.monotonic()-start, adversarial_weight=strength,
                       **values)
            if step:
                row.update(train_discriminator=loss_d.item(), train_supervised=supervised.item(),
                           train_adversarial=adversarial.item(), train_total=total.item())
            rows.append(row)
            if step % 500 == 0 or step == params.steps:
                print(variant, seed, row, flush=True)
            if row["score"] < best:
                best, best_at = row["score"], step
                save("best.pt", step)
    save("last.pt", params.steps)
    report = dict(variant=variant, seed=seed, parameters=sum(p.numel() for p in g.parameters()),
                  discriminator_parameters=sum(p.numel() for p in d.parameters()),
                  best_step=best_at, best_score=best, steps=params.steps, draws=draws,
                  initial=initial, batch=params.batch, best_sha=sha(folder/"best.pt"),
                  last_sha=sha(folder/"last.pt"), validation=rows)
    (folder/"complete.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    return {k:v for k,v in report.items() if k != "validation"}


def version():
    return {**contact_version(), **{f:sha(Path(__file__).with_name(f))
                                    for f in ("adversarial_contact.py", "fit_adversarial.py")}}


def run(a):
    if min(a.steps, a.interval, a.threads, a.batch) < 1:
        raise ValueError("Steps, interval, threads and batch size must be positive")
    if len(set(a.seeds)) != len(a.seeds) or len(set(a.variants)) != len(a.variants):
        raise ValueError("Duplicate seeds or variants")
    torch.set_num_threads(a.threads)
    if a.device == "cuda":
        assert torch.cuda.is_available()
        print("GPU", torch.cuda.get_device_name(), torch.__version__, flush=True)
    train, val = partitions(a.folders)
    t, v = tensors(train, a.device), tensors(val, a.device)

    def describe(z):
        return dict(ticks=len(z["tick"]), scenes=np.unique(z["scene"]).tolist(),
                    tasks=np.unique(z["task"]).tolist())

    setup = dict(training=describe(train), validation=describe(val), programs=version(),
                 panels={f.name:sha(f/"complete.json") for f in a.folders},
                 device=a.device, torch=torch.__version__, job=os.environ.get("SLURM_JOB_ID"),
                 selection="path_mm", validation_actions=6, contrast_weight=0.,
                 jitter_mm=JITTER_MM, warmup=WARMUP, full_weight_at=FULL_WEIGHT_AT,
                 max_weight=MAX_WEIGHT, interval=a.interval)
    print("Windows", setup["training"]["ticks"], setup["validation"]["ticks"], flush=True)
    a.output.mkdir(exist_ok=False)
    (a.output/"settings.json").write_text(json.dumps(setup, indent=2)+"\n")
    fits = []
    for seed in a.seeds:
        group = [fit(a.output, name, seed, t, v, train, a) for name in a.variants]
        assert len({(r["draws"], r["initial"]) for r in group}) == 1
        fits.extend(group)
    summary = dict(fits=fits, settings=sha(a.output/"settings.json"))
    (a.output/"complete.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--steps", type=int, default=1800)
    p.add_argument("--interval", type=int, default=100)
    p.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--batch", type=int, default=96)
    p.add_argument("--seeds", type=int, nargs="+", default=TRAIN_SEEDS)
    p.add_argument("--variants", choices=VARIANTS, nargs="+", default=VARIANTS)
    run(p.parse_args())
