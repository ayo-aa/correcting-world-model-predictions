"""Fit the matched timing GRUs and lock query choices before reading their labels."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from collect_response import sha
from response_design import GROUPS
from window_data import inputs, physical
from window_gru import WindowGRU, MODES, SEEDS, averages, objective, surface_mask

STEPS = 500
EVERY = 20


def versions():
    return {name:sha(Path(__file__).with_name(name)) for name in (
        "TIMING_WINDOW.md","window_data.py","window_gru.py","timing_window.py","fit_window.py",
        "critic_data.py","contact_tape.py","response_design.py","contact_panel.py")}


def save(path,data):
    with path.open("x") as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write("\n")


def indices(a):
    fit = np.flatnonzero(a.roles=="fit")
    check = np.flatnonzero(a.roles=="select")
    assert len(fit)==120 and len(check)==16
    groups = np.stack([fit[a.tasks[fit]==task] for task in GROUPS["train"]])
    assert groups.shape==(6,20) and np.array_equal(np.sort(groups.ravel()),fit)
    assert (a.tasks[check]=="cube_in_tray").all()
    return groups,check


def batches(groups, seed, steps):
    rng = np.random.default_rng(seed+620204)
    return np.stack([np.concatenate([rng.choice(t,4,replace=False) for t in groups]) for _ in range(steps)])


def update_data(a, b, restricted, device):
    rel, forecast = averages(b.success,b.state,restricted)
    keep = surface_mask(restricted).sum(1)>0
    return tuple(torch.as_tensor(v,device=device,dtype=torch.float32) for v in (
                 a.features,rel,forecast,b.valid,keep))


def fit(mode,seed,data,groups,val,steps=STEPS):
    device=data[0].device
    torch.manual_seed(seed)
    net = WindowGRU().to(device)
    opt = torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=1.e-4)
    seq = torch.tensor(batches(groups,seed,steps),device=device,dtype=torch.long)
    validation = torch.as_tensor(val,device=device)
    x,y,target,mask,delays = data
    scores,states,report = {},{},[]
    start=time.monotonic()
    for step in range(steps+1):
        if step%EVERY==0 or step==steps:
            net.eval()
            with torch.no_grad():
                value = net(x[validation],forecast=False)
                _,loss = objective(value,y[validation],None,None,delays)
                error = float(loss.item())
                assert np.isfinite(error)
                report.append(dict(step=step,mse=error))
                for key in (("selected","trained") if step else ("selected",)):
                    if key not in scores or error<scores[key]["mse"]:
                        scores[key] = report[-1]
                        states[key] = {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
            if step==steps:
                break
            net.train()
        idx = seq[step]
        opt.zero_grad(set_to_none=True)
        pred = net(x[idx],mode=="predictive")
        truth = target[idx] if mode=="predictive" else None
        loss,_ = objective(pred,y[idx],truth,mask[idx],delays)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        lr.step()
    return states,dict(mode=mode,seed=seed,history=report,selection=scores,
                      seconds=time.monotonic()-start,parameters=sum(p.numel() for p in net.parameters()))


def train(runs,out,restricted=False,device="cpu"):
    torch.set_num_threads(min(4,int(os.environ.get("SLURM_CPUS_PER_TASK",2))))
    torch.backends.cudnn.benchmark=False
    if device=="cuda":
        assert torch.cuda.is_available() and torch.cuda.device_count()==1
    a=inputs(runs,"fit")
    b=physical(runs,a)
    groups,val=indices(a)
    data=update_data(a,b,restricted,device)
    out.mkdir(exist_ok=False)
    info=dict(code=versions(),panels=b.provenance,fit_manifest=a.manifest,
              seeds=list(SEEDS),modes=list(MODES),restricted=restricted,steps=STEPS,
              device=torch.cuda.get_device_name() if device=="cuda" else "cpu",
              torch=str(torch.__version__),job=os.environ.get("SLURM_JOB_ID"))
    save(out/"settings.json", info)
    results=[]
    for seed in SEEDS:
        for key in MODES:
            states,stats = fit(key,seed,data,groups,val)
            path=out/f"{key}-{seed}.pt"
            torch.save(states,path)
            stats.update(file=path.name,sha=sha(path))
            results.append(stats)
            print(key,seed,stats["selection"],round(stats["seconds"],3),flush=True)
    save(out/"complete.json",dict(fits=results,settings=sha(out/"settings.json")))


def verify(runs, folder):
    info=json.loads((folder/"settings.json").read_text())
    meta=json.loads((folder/"complete.json").read_text())
    assert sha(folder/"settings.json")==meta["settings"]
    assert info["code"]==versions() and info["seeds"]==list(SEEDS) and info["modes"]==list(MODES)
    assert info["steps"]==STEPS and info["fit_manifest"]==sha(runs/"contact-fit-v1/complete.json")
    for name,digest in info["panels"].items():
        assert digest==sha(runs/name/"complete.json")
    assert [(d["seed"],d["mode"]) for d in meta["fits"]]==[(s,m) for s in SEEDS for m in MODES]
    for row in meta["fits"]:
        assert row["file"]==f'{row["mode"]}-{row["seed"]}.pt' and sha(folder/row["file"])==row["sha"]
        for key in ("selected","trained"):
            best=min((r for r in row["history"] if r["step"] or key=="selected"),key=lambda r:r["mse"])
            assert row["selection"][key]==best
    return info,meta


@torch.no_grad()
def lock(runs, folder, out):
    torch.set_num_threads(2)
    info,meta=verify(runs,folder)
    # The input path computes decisions from the archive's pre-action histories.
    # No window-test outcome directory is opened at this stage.
    a=inputs(runs,"test")
    x=torch.from_numpy(a.features)
    records={}
    for d in meta["fits"]:
        states=torch.load(folder/d["file"],map_location="cpu",weights_only=True)
        for key,state in states.items():
            model=WindowGRU().eval()
            model.load_state_dict(state,strict=True)
            scores,tape=model(x,forecast=d["mode"]=="predictive")
            assert torch.isfinite(scores).all()
            name=d["mode"]+("_trained" if key=="trained" else "")
            records.setdefault("score_"+name,[]).append(scores.numpy())
            if tape is not None:
                assert torch.isfinite(tape).all()
                records.setdefault("physical_"+name,[]).append(tape.numpy())
    out.mkdir(exist_ok=False)
    np.savez_compressed(out/"locked.npz",scene=a.scenes,
                        **{k:np.stack(values) for k,values in records.items()})
    sealed=dict(fit=sha(folder/"complete.json"),manifest=a.manifest,code=versions(),
                scenes=a.scenes.tolist(),locked=sha(out/"locked.npz"),restricted=info["restricted"])
    save(out/"complete.json",sealed)
    print("Locked",sealed["locked"],"for",len(a.scenes),"layouts")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--restricted",action="store_true")
    p.add_argument("--lock-from",type=Path)
    a=p.parse_args()
    if a.lock_from:
        lock(a.runs,a.lock_from,a.out)
    else:
        train(a.runs,a.out,a.restricted,a.device)
