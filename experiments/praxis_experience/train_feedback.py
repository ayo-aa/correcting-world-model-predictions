"""Fit a conditional correction from one observed support to new trajectories."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_

from physical_gru import PhysicalGRU, losses, objective, expand_memory
from response_design import FIT, HORIZON as H, MAX_OBJECTS as K
from transition_panel import Bank, assign_support, sha


def train_samples(bank, seed, steps, batch):
    """Two physical settings share the same commands, starts and layout split."""
    rng = np.random.default_rng(seed)
    count = steps*batch
    task = rng.choice(bank.names, count)
    rows = np.empty(count, dtype=int)
    for t in bank.names:
        indices = np.flatnonzero(task == t)
        rows[indices] = rng.choice(bank.windows[t], size=len(indices))
    support = assign_support(bank, bank, rows, rng)
    assert not np.any(bank.tasks[support] == bank.tasks[rows])
    assert not np.any(bank.scenes[support] == bank.scenes[rows])
    w = rng.choice(FIT, count)
    a = rng.integers(0, 4, count)
    return [bank.idx(z.reshape(steps, batch)) for z in (rows, support, w, a)]


def examples(train, query, rows, support, w, a):
    prior = train.support(support, w, a)
    proposal, goals = query.queries(rows, w)
    return prior, proposal, goals


def calibration(model, prior, setting):
    if hasattr(model, "privileged_memory"):
        return model.privileged_memory(setting)
    return model.observe(*prior)


def score_training_step(model, train, rows, support, w, a, second=None):
    # Evaluate the same new commands in two physical conditions.
    # Each prediction has access to exactly one executed support trajectory.
    rows, support, a = (torch.cat((z,z)) for z in (rows, support, a))
    w = torch.cat((w, torch.zeros_like(w) if second is None else second))
    prior, x, y = examples(train, train, rows, support, w, a)
    memory = calibration(model, prior, w)
    pred = model(x, expand_memory(memory))
    vals = losses(pred, y, x[4])
    err = (pred[1]-y[1]).reshape(2, -1, 4, H, K, 3)
    changed = err[0]-err[1]
    # Average over all six unordered pairs at each tick with equal weight.
    centered = changed[:, :, None] - changed[:, None, :]
    mask = x[4][:len(x[4])//2:4, None, None, None, :]
    change = ((centered.square().sum(-1)+.0004).sqrt()-.02)
    diff_loss = (change * mask).sum()/(mask.sum()*12*H)
    return objective(vals) + .5 * diff_loss, (*vals, diff_loss)


def validation_plan(train, validation):
    rng = np.random.default_rng(4851)
    rows = np.arange(validation.n)
    source = assign_support(train, validation, rows, rng)
    action = np.zeros_like(source)
    return [validation.idx(x) for x in (np.repeat(rows, len(FIT)), np.repeat(source, len(FIT)),
                                       np.tile(FIT, len(rows)), np.repeat(action, len(FIT)))]


@torch.no_grad()
def validate(model, train, validation, plan):
    model.eval()
    values = []
    for start in range(0, len(plan[0]), 32):
        idx = [v[start:start+32] for v in plan]
        prior, x, y = examples(train, validation, *idx)
        z = expand_memory(calibration(model, prior, idx[2]))
        pred = model(x, z)
        score = objective(losses(pred, y, x[4]))
        hand, obj, event = pred
        err = obj-y[1]
        m = x[4]
        gap = (hand[..., :3]-y[0][..., :3]).norm(dim=-1).mean()*50
        xyz = (err.norm(dim=-1)*m[:, None]).sum()*50/(H*m.sum())
        brier = ((event.sigmoid()-y[2]).square().mean(-1)*m[:, None]).sum()/(H*m.sum())
        d = err.reshape(-1,4,H,K,3)
        effect = ((d[:, :, None]-d[:, None, :]).norm(dim=-1)*m[::4,None,None,None]).sum()*50/(H*m.sum()*3)
        values.append(torch.stack([score,gap,xyz,effect,brier])*len(idx[0]))
    mean = (torch.stack(values).sum(0)/len(plan[0])).cpu().tolist()
    model.train()
    return dict(zip(("loss","pinch_mm","object_mm","effect_mm","event_brier"), mean, strict=True))


def save(file, value):
    temp = file.with_suffix(".partial")
    torch.save(value, temp)
    temp.replace(file)


def record(folder, obj):
    line = json.dumps(obj, allow_nan=False, sort_keys=True)
    with (folder/"history.jsonl").open("a") as f:
        f.write(line+"\n")
    print(line, flush=True)


def train(args, factory=PhysicalGRU, variant="gru", extra_files=(), sampler=train_samples):
    start = time.monotonic()
    device = torch.device(args.device)
    if device.type == "cuda":
        assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    out = args.output
    out.mkdir(exist_ok=False, parents=True)
    torch.backends.cudnn.benchmark = False
    data = Bank([args.panel, *args.extra], {"train"}, device)
    valid = Bank([args.panel], {"validation"}, device)
    assert not set(data.tasks).intersection(valid.tasks)
    plan = validation_plan(data, valid)
    sample = sampler(data, args.seed, args.steps, args.batch)
    model = factory(args.width).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.001)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.steps, eta_min=.00006)
    names = ["physical_gru.py","transition_panel.py","train_feedback.py","response_design.py","collect_response.py"]
    names.extend(extra_files)
    setup = dict(variant=variant, device=str(device), platform=torch.cuda.get_device_name(0) if device.type=="cuda" else "cpu",
                 torch=str(torch.__version__), seed=args.seed, train=len(data.meta), validation=len(valid.meta),
                 train_tasks=data.names.tolist(), validation_tasks=valid.names.tolist(),
                 parameters=sum(v.numel() for v in model.parameters()), width=args.width,
                 horizon=H, steps=args.steps, batch=args.batch, lr=args.lr, support=1, fit=FIT,
                 job=os.environ.get("SLURM_JOB_ID","local"),
                 code={n:sha(Path(__file__).with_name(n)) for n in names},
                 inputs={k.name:sha(k/"complete.json") for k in [args.panel, *args.extra]})
    (out/"run.json").write_text(json.dumps(setup,indent=2)+"\n")
    print(json.dumps(setup), flush=True)
    best, best_step = float("inf"), 0
    for step in range(args.steps+1):
        if step:
            optim.zero_grad(set_to_none=True)
            total, terms = score_training_step(model, data, *(v[step-1] for v in sample))
            total.backward()
            norm = clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optim.step()
            lr.step()
        if (step % args.check_every == 0) or step in (1, args.steps):
            scores = validate(model, data, valid, plan)
            if not np.isfinite(list(scores.values())).all():
                raise ArithmeticError("Validation produced nonfinite values")
            if step and scores["loss"] < best:
                best, best_step = scores["loss"], step
                save(out/"best.pt", dict(weights=model.state_dict(), step=step, validation=scores))
            if step:
                save(out/"last.pt", dict(weights=model.state_dict(), step=step, optimizer=optim.state_dict(),
                     scheduler=lr.state_dict(), validation=scores))
            record(out, dict(step=step, elapsed_s=round(time.monotonic()-start,2), validation=scores,
                    train_loss=float(total.detach()) if step else None,
                    gradient=float(norm) if step else None, best_step=best_step))
    result = dict(best_loss=best, best_step=best_step, best_sha=sha(out/"best.pt"),
                  last_sha=sha(out/"last.pt"), elapsed_s=time.monotonic()-start,
                  peak_bytes=torch.cuda.max_memory_allocated() if device.type=="cuda" else 0)
    (out/"complete.json").write_text(json.dumps(result, indent=2)+"\n")
    print(result, flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--extra", nargs="*", type=Path, default=[])
    p.add_argument("--device", choices=("cpu", "cuda"), required=True)
    p.add_argument("--steps", type=int, default=1800)
    p.add_argument("--check-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=1729)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--lr", type=float, default=.002)
    p.add_argument("--threads", type=int, default=2)
    return p


if __name__ == "__main__":
    train(parser().parse_args())
