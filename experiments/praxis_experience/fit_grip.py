"""Fit grasp value functions on first approaches with intervention labels."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from collect_response import sha
from contact_panel import LABELS
from critic_data import windows, labels
from critic_features import A, VARIANTS, build, forward, measured_hash, subset
from critic_goals import goals
from fit_contact import TRAIN_SEEDS
from grip_value import GripValue
from response_design import GROUP, GROUPS
from score_adversarial import load_pair


def objective(scores, y, weights):
    """Equally weight probability fitting and ordering within mixed cases.

    Each comparison pairs one success and one failure in the same scene,
    condition and continuation protocol. Tied binary targets have no preference.
    """
    base = F.binary_cross_entropy_with_logits(scores, y, reduction="none").mean(1)
    pos = y[:, :, None, :] * (1. - y[:, None, :, :])
    counts = pos.sum((1, 2))
    costs = F.softplus(scores[:, None, :, :] - scores[:, :, None, :])
    pairs = (costs * pos).sum((1, 2)) / counts.clamp_min(1.)
    balanced = (base * weights[:, None]).sum() / (2. * weights.sum())
    support = ((counts > 0) * weights[:, None]).sum()
    ranking = (pairs * weights[:, None]).sum() / support.clamp_min(1.)
    return balanced + ranking, balanced, ranking


def weights(rows, device):
    """One total vote per task, averaged across its active layouts."""
    ids = [r["task"] for r in rows]
    w = torch.tensor([1. / ids.count(t) for t in ids], device=device)
    return w / w.mean()


def taped(runs, records):
    info = json.loads((runs/"critic-tape-fit-v1/complete.json").read_text())
    assert info["panel"] == sha(runs/"contact-fit-v1/complete.json")
    assert {name:sha(Path(__file__).with_name(name)) for name in ("contact_tape.py","critic_tape.py")} == info["code"]
    by_scene = {r["scene"]:r for r in info["rows"]}
    assert len(by_scene) == len(records) == len(info["rows"])
    y = []
    for r in records:
        item = by_scene[r["scene"]]
        assert (item["task"], item["source"], item["panel"], item["first"]) == (
                r["task"],r["source_sha"],r["panel_sha"],r["tick"])
        if r["index"] is not None:
            assert r["index"] == len(y)
            window, = (q for q in item["rows"] if q["tick"] == r["tick"])
            y.append(np.array(window["hits"]).T > 0)
    return np.stack(y)


def partition(records):
    ordered = [r for r in records if r["index"] is not None]
    assert [r["index"] for r in ordered] == list(range(len(ordered)))
    assert len({r["source_sha"] for r in records}) == len({r["scene"] for r in records}) == len(records)
    train, select = [], []
    for r in ordered:
        if r["role"] == "fit":
            assert GROUP[r["task"]] == "train" and 41000 <= r["scene"] < 42000
            train.append(r["index"])
        else:
            assert r["role"] == "select" and r["task"] == "cube_in_tray" and 42000 <= r["scene"] < 42016
            select.append(r["index"])
    assert len(train) == 120 and len(select) == 16
    assert {ordered[i]["task"] for i in train} == set(GROUPS["train"])
    return ordered, train, select


def write_json(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def versions():
    return {k:sha(Path(__file__).with_name(k)) for k in (
        "grip_value.py","critic_goals.py","critic_data.py","critic_features.py","fit_grip.py",
        "score_adversarial.py","contact_probe.py","contact_model.py","contact_panel.py",
        "contact_tape.py","contact_replan.py","critic_rollouts.py","audit_critic_rollouts.py",
        "audit_contact_replan.py","placement_goal.py","response_design.py")}


def fit(output, key, seed, packed, y, split, steps, interval=20):
    rows, tr, va = split
    w = [weights([rows[k] for k in index], y.device) for index in (tr, va)]
    y0, y1 = y[tr], y[va]
    train, valid = subset(packed, tr), subset(packed, va)
    folder = output / f"{key}-{seed}"
    folder.mkdir(exist_ok=False)
    torch.manual_seed(seed + 900)
    critic = GripValue(trigger_only=key == "trigger").to(y.device)
    opt = torch.optim.AdamW(critic.parameters(), lr=.004, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=.0001)
    start = time.monotonic()
    history = []
    best = best_trained = np.inf
    for i in range(steps+1):
        if i > 0:
            opt.zero_grad(set_to_none=True)
            loss = objective(forward(critic, train), y0, w[0])[0]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 2., error_if_nonfinite=True)
            opt.step()
            schedule.step()
        if i % interval == 0 or i == steps:
            with torch.no_grad():
                val = forward(critic, valid)
                score, bce, rank = objective(val, y1, w[1])
                pred = val.sigmoid()
                choice = pred.mean(2).argmax(1)
                hits = y1[torch.arange(len(y1),device=y.device), choice].sum()
                row = dict(step=i, loss=score.item(), bce=bce.item(), ranking=rank.item(),
                           completed=int(hits), brier=(pred-y1).square().mean().item())
                history.append(row)
                if i > 0 and row["loss"] < best_trained:
                    best_trained = row["loss"]
                    torch.save(dict(variant=key, seed=seed, step=i, weights=critic.state_dict()),
                               folder/"trained.pt")
                if row["loss"] < best:
                    best = row["loss"]
                    torch.save(dict(variant=key, seed=seed, step=i, weights=critic.state_dict()),
                               folder/"best.pt")
    selected = min(history, key=lambda r:r["loss"])
    meta = dict(variant=key, seed=seed, best=selected, sha=sha(folder/"best.pt"),
                trained=min(history[1:], key=lambda r:r["loss"]), trained_sha=sha(folder/"trained.pt"),
                seconds=time.monotonic()-start)
    write_json(folder/"validation.json", dict(**meta, history=history))
    print(key, seed, selected["step"], round(selected["loss"], 4), selected["completed"],
          round(meta["seconds"], 2), flush=True)
    return meta


def load_critic(folder, info, device="cpu", trained_only=False):
    root = folder / f'{info["variant"]}-{info["seed"]}'
    key = "trained" if trained_only else "best"
    path = root / (key + ".pt")
    assert sha(path) == info["trained_sha" if trained_only else "sha"]
    report = json.loads((root/"validation.json").read_text())
    history = report.pop("history")
    assert report == info and min(history, key=lambda r:r["loss"]) == info["best"]
    assert min(history[1:], key=lambda r:r["loss"]) == info["trained"]
    saved = torch.load(path, map_location=device, weights_only=True)
    assert (saved["variant"], saved["seed"], saved["step"]) == (
        info["variant"], info["seed"], info[key]["step"])
    model = GripValue(trigger_only=info["variant"] == "trigger").to(device)
    model.load_state_dict(saved["weights"], strict=True)
    return model.eval().requires_grad_(False)


def run(root, runs, output, predictors, continuation="live", device="cpu",
        steps=500, seeds=TRAIN_SEEDS, variants=VARIANTS, interval=20, cache=None):
    torch.set_num_threads(2)
    if device=="cuda":
        assert torch.cuda.device_count() == 1
    records, x = windows(runs/"contact-fit-v1", ["fit", "select"])
    split = partition(records)
    if cache is None:
        target = goals(root, records, x)
    else:
        with np.load(cache, allow_pickle=False) as mem:
            target = mem["goals"]
            assert measured_hash(records, x, target) == str(mem["sha"])
    if continuation == "tape":
        y = taped(runs, records)
        hashes = ["critic-tape-fit-v1"]
    else:
        assert continuation == "live"
        y = labels(runs, "fit", records, n=6)["success"]
        hashes = [f"critic-fit-{i}{tag}-v1" for i in range(6) for tag in ("", "-audit")]
    assert y.shape == (136, A, 2)
    ordered, tr, va = split
    inputs = measured_hash(records, x, target)
    def counts(ids):
        a = y[ids]
        return dict(layouts=len(ids), fixed=a.sum((0,2)).tolist(),
                    mixed=int((a.max(1)!=a.min(1)).sum()),
                    hindsight_shared=int(a.sum(2).max(1).sum()),
                    hindsight_aware=int(a.max(1).sum()))
    summary = dict(programs=versions(), panels={k:sha(runs/k/"complete.json") for k in hashes},
                   inputs=inputs, forecasts=sha(predictors/"complete.json"),
                   record_ids=[r["scene"] for r in ordered], fit=counts(tr), select=counts(va),
                   continuation=continuation, seeds=list(seeds), variants=list(variants),
                   steps=steps, interval=interval, device=device, torch=torch.__version__,
                   job=os.environ.get("SLURM_JOB_ID"), action_names=list(LABELS),
                   validation_fixed=int(y[va].sum((0,2)).argmax()))
    print("Data", summary["fit"], summary["select"], inputs, flush=True)
    output.mkdir(exist_ok=False)
    write_json(output/"settings.json", summary)
    labels_tensor = torch.as_tensor(y, device=device, dtype=torch.float32)
    results = []
    held = {}
    for seed in seeds:
        forecasters = {key:load_pair(predictors, key, seed, device) for key in ("supervised", "adversarial")}
        data, rules = build(x, target, forecasters, seed, device)
        for key in variants:
            meta = fit(output, key, seed, data[key], labels_tensor, split, steps, interval)
            results.append(meta)
            loaded = load_critic(output, meta, device)
            prob = forward(loaded,subset(data[key],va)).sigmoid()
            score = int(labels_tensor[va][torch.arange(len(va),device=device),prob.mean(-1).argmax(1)].sum())
            assert score == meta["best"]["completed"]
            held[f"{key}_{seed}"] = prob.cpu().numpy()
            alt = load_critic(output, meta, device, trained_only=True)
            alt_prob = forward(alt, subset(data[key],va)).sigmoid()
            held[f"{key}_trained_{seed}"] = alt_prob.cpu().numpy()
        for key, vals in rules.items():
            held[f"{key}_{seed}"] = vals[va].cpu().numpy()
    np.savez_compressed(output/"selection.npz", success=y[va], **held)
    write_json(output/"complete.json", dict(fits=results, settings=sha(output/"settings.json"),
                                          selection=sha(output/"selection.npz")))
    print("Finished", len(results), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root","runs","output","predictors"):
        p.add_argument(key, type=Path)
    p.add_argument("--continuation",choices=("live","tape"),default="live")
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--cache",type=Path)
    p.add_argument("--steps",type=int,default=500)
    p.add_argument("--interval",type=int,default=20)
    p.add_argument("--seeds",type=int,nargs="+",default=TRAIN_SEEDS)
    p.add_argument("--variants",nargs="+",choices=VARIANTS,default=VARIANTS)
    run(**vars(p.parse_args()))
