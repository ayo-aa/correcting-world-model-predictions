"""Paired, task-held-out forecast and movement recovery evaluation.

Plan and denominators are specified in RESPONSE_EVALUATION.md. The main
comparison never passes hidden setting IDs or query outcomes to a deployable
model. The predictor used as a reference is always run at ordinary settings.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from balanced_response import FACTORIES as DIAGNOSTIC
from physical_gru import expand_memory
from reference_moves import PRIMARY
from response_controls import FACTORIES as CONTROLS
from response_design import GROUP, HORIZON as H, MAX_OBJECTS as K, WORLDS, RECOMBINE
from transition_panel import Bank, pad, sha, predictor_inputs, realized

METHODS = {**CONTROLS, **DIAGNOSTIC}
METRICS = ("pinch_mm", "object_mm", "effect_mm", "moving_effect_mm", "event_brier",
           "contact_brier", "release_brier", "chosen", "recovery_mm", "best_mm", "original_mm",
           "regret_mm", "change_success", "success", "original_success", "can_succeed",
           "eligible", "movement_count", "close", "end_effect_mm", "closure_error")


def load_model(path, device="cpu"):
    run = json.loads((path/"run.json").read_text())
    checks = json.loads((path/"complete.json").read_text())
    assert sha(path/"best.pt") == checks["best_sha"]
    assert sha(path/"last.pt") == checks["last_sha"]
    for key in ("physical_gru.py", "transition_panel.py", "response_design.py"):
        assert run["code"][key] == sha(Path(__file__).with_name(key))
    assert set(run["train_tasks"]) == {k for k,v in GROUP.items() if v == "train"}
    assert run["validation_tasks"] == ["cube_in_tray"]
    state = torch.load(path/"best.pt", map_location=device, weights_only=True)
    assert checks["best_step"] == state["step"]
    name = run.get("variant", "gru")
    model = METHODS[name](run["width"]).to(device)
    model.load_state_dict(state["weights"])
    model.eval()
    return model, name, int(run["seed"])


class Past:
    """Earlier interactions in scenes reserved for support acquisition."""
    def __init__(self, path, device):
        summary = json.loads((path/"complete.json").read_text())
        assert sha(path/"support.npz") == summary["sha"]
        assert sha(Path(__file__).with_name("reference_moves.py")) == summary["generator"]
        with np.load(path/"support.npz") as f:
            np.testing.assert_array_equal(f["worlds"], WORLDS)
            np.testing.assert_array_equal(f["primary"], PRIMARY)
            data = {k:f[k] for k in ("past","requested","prior_hand","prior_obj","hand","obj","size")}
            self.scenes = f["scene"]
            self.tasks = f["task"]
        for k in ("prior_obj","obj","size"):
            data[k] = pad(data[k], -2)
        data["mask"] = np.zeros((len(self.scenes), K))
        data["mask"][:, 0] = 1
        for k in ("requested", "obj", "hand"):
            data[k] = np.expand_dims(data[k], 2 if k != "requested" else 1)
        self.data = {k:torch.as_tensor(v, device=device, dtype=torch.float32) for k,v in data.items()}

    def sample(self, indices, w):
        a = torch.zeros_like(indices)
        return predictor_inputs(self.data, indices, a), realized(self.data, indices, w, a)


def lag_fit(inputs, measured):
    """Direct least squares on requested wrist and observed pinch displacement."""
    past, h, _, _, _, u = inputs
    positions = torch.cat((past[..., :3],u[..., :3]), 1)
    obs = measured[0][..., :3] / 20.
    error = []
    for d in range(5):
        j = past.shape[1]-d
        expected = positions[:, j:j+H] - h[:, -1:, :3]
        error.append((expected-obs).square().mean((1,2)))
    return torch.stack(error, -1).argmin(-1)


def follow(x, delay):
    """Local approximation. Carry a nearby object while the fingers stay closed."""
    past, h, obj, _, mask, u = x
    n = len(h)
    src = torch.cat((past, u), 1)
    idx = past.shape[1] + torch.arange(H, device=h.device)[None]-delay[:, None]
    delivered = src[torch.arange(n, device=h.device)[:, None], idx]
    motion = (delivered[..., :3]-h[:, -1:, :3])*20.
    grip = u[..., 12]
    dh = torch.cat((motion, (grip - h[:, -1:, 3]).unsqueeze(-1)), -1)
    location = h[:, -1:, 4:7]+motion/20.
    x0 = obj[:, -1]
    now = x0
    positions, codes = [], []
    previous = h[:, -1:, 4:7]
    closed = (h[:, -1:, 3] >= .25) & ((x0-previous).norm(dim=-1) < .045)
    closed &= mask.bool()
    for t in range(H):
        y = location[:, t:t+1]
        retain = (grip[:, t:t+1] >= .25) & closed
        now = now + (y-previous)*retain[:, :, None]
        touched = (grip[:, t:t+1] >= .25) & ((now-y).norm(dim=-1) < .045) & mask.bool()
        codes.append(torch.stack((touched, touched & ~closed, touched & closed, ~touched & closed), -1))
        positions.append((now-x0) * 20.)
        closed, previous = touched, y
    # Saturated logits represent a deterministic contact rule.
    return dh, torch.stack(positions, 1), torch.stack(codes, 1).float()*40-20


def closest(x):
    _, h, pos, _, mask, _ = x
    dist = (h[:, -1:, 4:7] - pos[:, -1]).norm(dim=-1)
    return dist.masked_fill(mask == 0, torch.inf).min(-1)


def recovery_distance(pinch, obj, ref_hand, ref_obj, near):
    """Mean of two trajectory distances in mm on each of four actions."""
    j = near.view(-1, 1, 1, 1).expand(-1,H,1,3)
    object_error = (obj-ref_obj).gather(2,j).squeeze(2).norm(dim=-1).mean(1)
    pinch_error = (pinch[..., :3]-ref_hand[..., :3]).norm(dim=-1).mean(1)
    return ((pinch_error + object_error)*25.).reshape(-1,4)


def choose(x, predicted, reference):
    _, near = closest(x)
    return recovery_distance(*predicted[:2], *reference, near).argmin(-1)


def metrics(x, predicted, chosen, truth, nominal, passed, eligible):
    # No simulator consequence enters 'choose'. This is the first function
    # to receive achieved query motion, true ordinary trajectories or success.
    hand, obj, logits = predicted
    yh, yo, yt = truth
    near_dist, near = closest(x)
    cost = recovery_distance(yh, yo, *nominal, near)
    got = cost.gather(1, chosen[:, None])[:, 0]
    oracle = cost.min(-1).values
    success = passed.gather(1, chosen[:, None])[:, 0]
    n = len(chosen)
    mask = x[4][::4]
    assert torch.equal(mask.repeat_interleave(4,0), x[4])
    def valid_mean(v):
        return (v*mask).sum(-1) / mask.sum(-1)
    dh = (hand - yh).view(n,4,H,4)
    dx = (obj - yo).view(n,4,H,K,3)
    event = (logits.sigmoid() - yt).square().reshape(n,4,H,K,4).mean((1,2))
    pair = (dx[:,:,None]-dx[:,None,:]).norm(dim=-1).sum((1,2))*(50./12.)
    gap = pair.mean(1)
    moved = (yo.reshape(n,4,H,K,3).norm(dim=-1).amax((1,2)) >= .1) & mask.bool()
    active = (gap * moved).sum(-1)/moved.sum(-1).clamp_min(1)
    stats = (dh[..., :3].norm(dim=-1).mean((1,2))*50.,
             valid_mean(dx.norm(dim=-1).mean((1,2)))*50., valid_mean(gap),
             active, valid_mean(event.mean(-1)), valid_mean(event[...,0]), valid_mean(event[...,3]),
             chosen.float(), got, oracle, cost[:,0], got-oracle, passed.amax(1)-passed.amin(1),
             success, passed[:,0], passed.amax(1), eligible, moved.sum(-1),
             (near_dist[::4]<.05).float(), valid_mean(pair[:, -1]), dh[...,3].abs().mean((1,2)))
    assert len(stats)==len(METRICS)
    return torch.stack(stats,-1)


def memories(model, past, device):
    ns, nw = len(past.scenes), len(WORLDS)
    p = torch.arange(ns,device=device).repeat_interleave(nw)
    w = torch.arange(nw,device=device).repeat(ns)
    data = past.sample(p,w)
    if model is None:
        z = (lag_fit(*data),)
    elif hasattr(model, "privileged_memory"):
        z = model.privileged_memory(w)
    else:
        z = model.observe(*data)[:2]
    return tuple(v.reshape(ns,nw,*v.shape[1:]) for v in z)


def select_memory(codes, source, world, mode):
    # The evaluator indexes the earlier measurement. Only the resulting
    # estimates and the candidate's inputs reach a deployable predictor.
    if mode=="mismatch":
        # Change lag only if possible. Keep the pad coefficient unchanged.
        alternate = [next((j for j,v in enumerate(WORLDS) if d!=v[0] and c==v[1]), i)
                     for i,(d,c) in enumerate(WORLDS)]
        wrong = torch.as_tensor(alternate, device=world.device)[world]
        # The unique interpolation value has no matched alternative.
        world = torch.where(wrong==world, torch.zeros_like(world), wrong)
    if mode in ("swap_pad","swap_arm","swap_friction"):
        original_world = world
        alternate = [next((j for j,v in enumerate(WORLDS) if d==v[0] and c!=v[1]), i)
                     for i,(d,c) in enumerate(WORLDS)]
        world = torch.as_tensor(alternate,device=world.device)[world]
    out = [v[source, world] for v in codes]
    if mode=="swap_pad":
        out[0]=codes[0][source,original_world]
    if mode=="swap_arm":
        out[1]=codes[1][source,original_world]
    if mode in ("arm", "zero"):
        out[1]=torch.zeros_like(out[1])
    if mode in ("pad", "zero"):
        out[0]=torch.zeros_like(out[0])
    return expand_memory(out)


@torch.no_grad()
def evaluate(path, reference_path, folder, dest, part, batch, device="cpu"):
    start=time.monotonic()
    reference, refname, _ = load_model(reference_path,device)
    assert refname=="known_both"
    data = Bank([folder/"response-held-v2"], {"bowl","stack","stress"}, device)
    prior = Past(folder/"response-support-v1", device)
    assert not set(prior.scenes) & set(data.scenes)
    assert not set(prior.tasks) & set(data.tasks)
    if path is None:
        model, name, seed = None, "direct", 0
    else:
        model, name, seed = load_model(path,device)
    if part=="primary":
        select = (data.methods=="nominal") & np.isin(data.tasks,[k for k,g in GROUP.items() if g in ("bowl","stack")])
        rows, worlds, sources = np.flatnonzero(select), RECOMBINE, PRIMARY
    elif part=="all":
        rows, worlds, sources = np.arange(data.n), range(len(WORLDS)), PRIMARY
    elif part=="extra":
        rows, worlds, sources = np.flatnonzero(data.methods=="nominal"), RECOMBINE, (1,3,6)
    else:
        raise ValueError(part)
    modes = ["match"]
    if name=="gru":
        modes += ["zero","arm","pad","mismatch","swap_pad","swap_arm","swap_friction"]
    if name=="known_delay":
        modes += ["estimated"]
    if name=="balanced":
        modes += ["arm"]
    if name=="direct":
        modes += ["static"]
    base = np.stack(np.meshgrid(rows, worlds, sources, indexing="ij"),-1).reshape(-1,3)
    indices = data.idx(base)
    codes = memories(model, prior, device)
    if name=="known_delay":
        measured = memories(None, prior, device)
    results = []
    for offset in range(0, len(indices), batch):
        i, w, s = indices[offset:offset+batch].T
        x,y = data.queries(i,w)
        ids, z = i.repeat_interleave(4), torch.zeros_like(i).repeat_interleave(4)
        nominal = realized(data.data, ids,z,z)
        # Compute this target at ordinary settings from the original command;
        # 'reference' never sees any measurements or effects from the query.
        rinputs = predictor_inputs(data.data, i, torch.zeros_like(i))
        targets = reference(rinputs, reference.privileged_memory(torch.zeros_like(i)))[:2]
        target = tuple(v.repeat_interleave(4,0) for v in targets)
        passed = data.data["flags"][i,w,:,0]
        eligible = 1.-data.data["already"][i]
        scores = []
        for mode in modes:
            if mode=="estimated":
                # Estimate the integer delay solely from the previous measurement.
                delay = select_memory(measured,s,w,"match")[0].float()/2.-1.
                a = torch.stack([delay, delay.square(), delay*0., delay*0.], -1)
                mem = a, torch.zeros_like(a)
            else:
                mem = select_memory(codes,s,w,mode)
            if model is None:
                pred = follow(x,mem[0])
                if mode=="static":
                    pred = torch.zeros_like(pred[0]), torch.zeros_like(pred[1]), torch.full_like(pred[2],-20.)
            else:
                pred = model(x, mem)
            chosen = choose(x,pred,target)
            scores.append(metrics(x,pred,chosen,y,nominal,passed,eligible))
        results.append(torch.stack(scores,1).cpu().numpy())
    values = np.concatenate(results)
    assert np.isfinite(values).all()
    dest.mkdir(parents=True,exist_ok=True)
    out = dest / f"{name}-{seed}-{part}.npz"
    assert not out.exists()
    with out.with_suffix(".partial").open("xb") as f:
        np.savez_compressed(f, results=values, modes=modes, columns=METRICS, index=base,
                            task=data.tasks, method=data.methods, scene=data.scenes,
                            tick=[r[3] for r in data.meta], fit=name, seed=seed, part=part,
                            plan_sha=sha(Path(__file__).with_name("RESPONSE_EVALUATION.md")),
                            program=sha(Path(__file__)), source=sha(folder/"response-support-v1"/"support.npz"),
                            checkpoint=(sha(path/"best.pt") if path else "direct"),
                            reference=sha(reference_path/"best.pt"), runtime=time.monotonic()-start)
    out.with_suffix(".partial").replace(out)
    print(out.name, values.shape, round(time.monotonic()-start,2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("reference",type=Path)
    p.add_argument("models",nargs="+")
    p.add_argument("--part", choices=("all","primary","extra"),default="primary")
    p.add_argument("--batch",type=int,default=64)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    for name in a.models:
        evaluate(None if name=="direct" else Path(name), a.reference, a.folder,a.dest,a.part,a.batch,a.device)
