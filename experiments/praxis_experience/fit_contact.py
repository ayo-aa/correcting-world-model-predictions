"""Fit paired surface responses and a recognizer from independent training examples."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F

from contact_model import (SurfaceMotion, SurfaceRecognition, metrics, motion_loss, recognition_inputs, target)
from contact_results import batch, read, tensors
from response_design import GROUP, GROUPS
from collect_response import sha

VARIANTS=("path","contrast","recognition")
TRAIN_SEEDS=(1729,2718,3141)


def partitions(folders):
    """Disallow practice, query and validation records inside a fit."""
    tr,va=[],[]
    seen=set()
    for f in folders:
        info=json.loads((f/"complete.json").read_text())
        assert info["training"] and set(info.get("roles",[]))<={"fit","select"}
        if "specification" in info:
            assert info["specification"]==sha(Path(__file__).with_name("CONTACT_TRANSFER.md"))
        for a in read(f):
            task=str(a["task"])
            scene=int(a["scene"])
            source=str(a["source"])
            assert source not in seen
            seen.add(source)
            assert (13000<=scene<13100 or 41000<=scene<42016)
            assert str(a["group"])==GROUP[task] and GROUP[task] in ("train","validation")
            if scene>=41000:
                assert (GROUP[task]=="validation")== (scene>=42000)
            if GROUP[task]=="train":
                tr.append(a)
            else:
                va.append(a)
    assert {str(v["task"]) for v in tr}==set(GROUPS["train"])
    assert {str(v["task"]) for v in va}==set(GROUPS["validation"])
    for key in ("source","task","scene"):
        assert not ({str(v[key]) for v in tr}&{str(v[key]) for v in va})
    return batch(tr),batch(va)


def sample(meta,seed,steps,size,device):
    rng=np.random.default_rng(seed+1107)
    n=steps*size
    task=rng.choice(np.unique(meta["task"]),n)
    indices=np.empty(n,dtype=np.int64)
    for name in np.unique(task):
        where=np.flatnonzero(task==name)
        indices[where]=rng.choice(np.flatnonzero(meta["task"]==name),len(where))
    action=rng.integers(meta["requested"].shape[1],size=n)
    return tuple(torch.as_tensor(v.reshape(steps,size),device=device) for v in (indices,action))


def recognition_loss(net,x,h,p,generator,noise,validation=False):
    inp=recognition_inputs(x,h,p,noise,generator)
    logits=net(*inp)
    truth=torch.arange(2,device=h.device).repeat(len(h)).float()
    if validation:
        q=logits.sigmoid()
        correct=truth*q+(1.-truth)*(1.-q)
        return torch.stack([(q-truth).square(),F.softplus(logits)-truth*logits,
                            correct,(correct>.5).float()+.5*(correct==.5).float()],-1).view(len(h),2,4).mean(1)
    return F.binary_cross_entropy_with_logits(logits,truth)


@torch.inference_mode()
def validate(net,data,variant,device):
    # Same sensor perturbation at every validation to keep step selection paired.
    generator=torch.Generator(device=device).manual_seed(59343)
    net.eval()
    total=[]
    ids=torch.arange(len(data["scene"]),device=device)
    for i in ids.split(32):
        idx=i.repeat_interleave(2)
        act=torch.arange(2,device=device).repeat(len(i))
        x,h,p,t=target(data,idx,act)
        if variant=="recognition":
            v=recognition_loss(net,x,h,p,generator,1.,True)
        else:
            v=metrics(net(x),p,x[4])
        total.append(v.reshape(len(i),2,-1).mean(1))
    values=torch.cat(total)
    assert torch.isfinite(values).all()
    scenes=data["scene"]
    macro=torch.stack([values[scenes==j].mean(0) for j in torch.unique(scenes)]).mean(0)
    if variant=="recognition":
        columns=("brier","cross_entropy","mean_correct_probability","accuracy")
        score=macro[0]
    else:
        columns=("signal_mm","contrast_mm","path_mm","effect_mse","predicted_mm")
        score=macro[1]
    net.train()
    return dict(score=score.item(),**dict(zip(columns,macro.cpu().tolist())))


def factory(variant):
    assert variant in VARIANTS
    return SurfaceRecognition() if variant=="recognition" else SurfaceMotion()


def fit(root,variant,seed,training,validation,meta,params):
    folder=root/f"{variant}-{seed}"
    folder.mkdir(exist_ok=False)
    torch.manual_seed(seed)
    device=params.device
    generator=torch.Generator(device=device).manual_seed(seed+172)
    model=factory(variant).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001)
    decay=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=params.steps,eta_min=.00006)
    examples,actions=sample(meta,seed,params.steps,params.batch,device)
    def digest():
        return hashlib.sha256(examples.cpu().numpy().tobytes()+actions.cpu().numpy().tobytes()).hexdigest()
    best=np.inf
    best_at=None
    rows=[]
    start=time.monotonic()
    for step in range(params.steps+1):
        if step:
            i=step-1
            x,h,p,t=target(training,examples[i],actions[i])
            optimizer.zero_grad(set_to_none=True)
            if variant=="recognition":
                loss=recognition_loss(model,x,h,p,generator,1.)
            else:
                out=model(x)
                loss=motion_loss(out,p,t,x[4],1. if variant=="contrast" else 0.)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            decay.step()
        if step%params.interval==0 or step==params.steps:
            v=validate(model,validation,variant,device)
            row=dict(step=step,seconds=time.monotonic()-start,**v)
            rows.append(row)
            if step==0 or step%500==0 or step==params.steps:
                print(variant,seed,row,flush=True)
            if row["score"]<best:
                best=row["score"]
                best_at=step
                torch.save(dict(variant=variant,seed=seed,weights=model.state_dict(),step=step),
                           folder/"best.pt")
    torch.save(dict(variant=variant,seed=seed,weights=model.state_dict(),step=params.steps),folder/"last.pt")
    report=dict(variant=variant,seed=seed,parameters=sum(p.numel() for p in model.parameters()),
                best_step=best_at,best_score=best,steps=params.steps,draws=digest(),batch=params.batch,
                best_sha=sha(folder/"best.pt"),last_sha=sha(folder/"last.pt"),validation=rows)
    (folder/"complete.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return {k:v for k,v in report.items() if k!="validation"}


def version():
    return {f:sha(Path(__file__).with_name(f)) for f in ("contact_model.py","contact_results.py",
            "fit_contact.py","physical_gru.py","contact_panel.py","CONTACT_TRANSFER.md","response_design.py")}


def run(a):
    torch.set_num_threads(a.threads)
    if a.device=="cuda":
        assert torch.cuda.is_available()
        print("GPU",torch.cuda.get_device_name(),torch.__version__,flush=True)
    train,val=partitions(a.folders)
    t,v=tensors(train,a.device),tensors(val,a.device)
    def describe(z):
        return dict(ticks=len(z["tick"]),scenes=np.unique(z["scene"]).tolist(),tasks=np.unique(z["task"]).tolist())
    setup=dict(training=describe(train),validation=describe(val),programs=version(),
               panels={f.name:sha(f/"complete.json") for f in a.folders},device=a.device,torch=torch.__version__,
               job=os.environ.get("SLURM_JOB_ID"))
    print("Windows",setup["training"]["ticks"],setup["validation"]["ticks"],flush=True)
    a.output.mkdir(exist_ok=False)
    (a.output/"settings.json").write_text(json.dumps(setup,indent=2)+"\n")
    fits=[]
    for seed in a.seeds:
        group=[fit(a.output,name,seed,t,v,train,a) for name in a.variants]
        assert len({r["draws"] for r in group})==1
        fits.extend(group)
    summary=dict(fits=fits,settings=sha(a.output/"settings.json"))
    (a.output/"complete.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("folders",type=Path,nargs="+")
    p.add_argument("--steps",type=int,default=1800)
    p.add_argument("--interval",type=int,default=100)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--batch",type=int,default=96)
    p.add_argument("--seeds",type=int,nargs="+",default=TRAIN_SEEDS)
    p.add_argument("--variants",choices=VARIANTS,nargs="+",default=VARIANTS)
    run(p.parse_args())
