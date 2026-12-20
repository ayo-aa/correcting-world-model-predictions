"""Select a practice action before seeing any consequences or later proposals."""
from __future__ import annotations

import json
from pathlib import Path
from itertools import product
import numpy as np
import torch

from collect_response import sha
from contact_model import target
from contact_panel import LABELS
from contact_results import tensors
from fit_contact import factory, TRAIN_SEEDS, VARIANTS, version

ACTIONS = len(LABELS)
INPUTS = ("past", "prior_hand", "prior_obj", "size", "mask", "requested")


def models(folder, seeds=TRAIN_SEEDS):
    """Validate the panel and checkpoint lineage before any target scoring."""
    info = json.loads((folder/"complete.json").read_text())
    assert sha(folder/"settings.json") == info["settings"]
    spec = json.loads((folder/"settings.json").read_text())
    assert version() == spec["programs"]
    for k,digest in spec["panels"].items():
        assert sha(folder.parent/k/"complete.json") == digest
    fits = {}
    draws = {}
    for d in info["fits"]:
        key = (kind,seed) = d["variant"],d["seed"]
        assert key not in fits
        root = folder/f"{kind}-{seed}"
        report = json.loads((root/"complete.json").read_text())
        assert {k:v for k,v in report.items() if k != "validation"} == d
        assert min(report["validation"],key=lambda r:r["score"])["step"] == d["best_step"]
        assert sha(root/"best.pt") == d["best_sha"] and sha(root/"last.pt") == d["last_sha"]
        assert draws.setdefault(seed,d["draws"]) == d["draws"]
        checkpoint = torch.load(root/"best.pt",map_location="cpu",weights_only=True)
        assert (checkpoint["variant"],checkpoint["seed"],checkpoint["step"]) == (*key,d["best_step"])
        model = factory(kind)
        model.load_state_dict(checkpoint["weights"],strict=True)
        assert d["parameters"] == sum(v.numel() for v in model.parameters())
        fits[key] = model.eval()
    assert set(fits) == set(product(VARIANTS,seeds))
    return fits


def gate(a):
    """One stopping rule shared by all methods, with one row per practice scene."""
    scenes = np.unique(a["scene"])
    selected = []
    for scene in scenes:
        indices = np.flatnonzero(a["scene"] == scene)
        indices = indices[np.argsort(a["tick"][indices])]
        assert len(np.unique(a["tick"][indices])) == len(indices)
        choice = -1
        for i in indices:
            if a["already"][i]:
                break
            h = a["prior_hand"][i,-1]
            p = a["prior_obj"][i,-1,a["mask"][i].astype(bool)]
            distance = np.linalg.norm(p-h[4:7],axis=1).min()
            close = a["requested"][i,0,:,12].max()-h[3]
            if distance < .06 and close > .10:
                choice = int(i)
                break
        selected.append(choice)
    return scenes,np.array(selected,dtype=np.int64)


def proposals(a, indices):
    """The information at a common decision excludes all realized consequences."""
    assert np.all(indices >= 0)
    data = tensors({k:a[k][indices] for k in INPUTS},"cpu")
    x = [data[k].repeat_interleave(ACTIONS, dim=0) for k in INPUTS[:-1]]
    x.append(data["requested"].flatten(0,1))
    return tuple(x)


def geometry(x):
    _,h,obj,_,mask,u = x
    approx = h[:,-1:,4:7]+u[:,:,:3]-h[:,-1:,:3]
    dist2 = (obj[:,-1,None]-approx[:,:,None]).square().sum(-1)
    best = dist2.masked_fill(~mask[:,None].bool(),float("inf")).amin(-1)
    score = (u[:,:,12]*torch.exp(-.5*best/.03**2)).sum(1)
    return score.reshape(-1,ACTIONS)


def separation(x,fits):
    delta = torch.stack([m(x)[1] for (name,_),m in fits.items() if name=="contrast"]).mean(0)
    score = (delta.square().sum(-1)*x[4][:,None]).sum((1,2))/(delta.shape[1]*x[4].sum(1))
    return score.reshape(-1,ACTIONS)


def policies(a,fits):
    scenes,idx = gate(a)
    valid = idx>=0
    n = len(scenes)
    one = np.eye(ACTIONS)
    weights = {name:np.tile(one[i],(n,1)) for i,name in enumerate(LABELS)}
    weights["uniform"] = np.full((n,ACTIONS),1./ACTIONS)
    if np.any(valid):
        x = proposals(a,idx[valid])
    for name,rule in (("geometry",geometry),("learned",lambda x:separation(x,fits))):
        w = weights["original"].copy()
        if np.any(valid):
            values = rule(x)
            assert torch.isfinite(values).all()
            w[valid] = one[values.argmax(1).numpy()]
        weights[name] = w
    return scenes,idx,weights


@torch.inference_mode()
def observations(a,idx,fits,noise=1.,draws=16):
    """One sensor draw per scene and setting, paired across the six commands."""
    q = np.full((len(idx),ACTIONS,2,draws),.5)
    valid = idx>=0
    if not valid.any():
        return q
    data = tensors(a,"cpu")
    count = int(valid.sum())
    case = torch.from_numpy(idx[valid]).repeat_interleave(ACTIONS)
    action = torch.arange(ACTIONS).repeat(count)
    x,h,p,_ = target(data,case,action)
    x = tuple(v.repeat_interleave(2,dim=0) for v in x)
    g = torch.Generator().manual_seed(103771)
    networks = [m for (variant,_),m in fits.items() if variant=="recognition"]
    for j in range(draws):
        hh = h.view(count,ACTIONS,2,*h.shape[2:]).clone()
        pp = p.view(count,ACTIONS,2,*p.shape[2:]).clone()
        hh[...,:3] += torch.randn((count,1,2,h.shape[2],3),generator=g)*(noise/50.)
        pp += torch.randn((count,1,2,*p.shape[2:]),generator=g)*(noise/50.)
        args = (x,hh.flatten(0,2),pp.flatten(0,2))
        prob = torch.stack([m(*args).sigmoid() for m in networks]).mean(0)
        q[valid,:,:,j] = prob.view(count,ACTIONS,2).numpy()
    assert np.isfinite(q).all() and q.min()>=0. and q.max()<=1.
    return q


def bootstrap(x):
    a = np.asarray(x,dtype=float)
    assert a.ndim==1 and len(a)>0
    samples = np.random.default_rng(9147).choice(a,size=(100000,len(a))).mean(1)
    return np.quantile(samples,[.025,.975]).tolist()


def classification(prob,w):
    correct = np.stack((1.-prob[:,:,0],prob[:,:,1]),axis=2)
    values = {"brier":(1.-correct)**2,
              "accuracy":(correct>.5).astype(float)+.5*(correct==.5),
              "log_loss":-np.log(np.clip(correct,1.e-10,1.)),
              "p_true":correct}
    # Score each realized action before marginalizing the uniform choice.
    scene = {k:(w*v.mean((2,3))).sum(1) for k,v in values.items()}
    return {k:float(v.mean()) for k,v in scene.items()},scene["brier"]


@torch.inference_mode()
def practice(a,fits,draws=16):
    scenes,idx,weights = policies(a,fits)
    valid = idx>=0
    out = dict(count=len(scenes),qualified=int(valid.sum()),
        ticks={str(s):int(a["tick"][k]) if k>=0 else None for s,k in zip(scenes,idx,strict=True)},
        choices={k:w[valid].argmax(1).tolist() for k,w in weights.items() if k != "uniform"},
        recognition={})
    # All policy choices are frozen before evaluating a completed movement.
    for noise in (0,1,3):
        probs = observations(a,idx,fits,noise,draws)
        results, by_scene = {},{}
        for name,w in weights.items():
            results[name],by_scene[name] = classification(probs,w)
        for name,b in by_scene.items():
            d = by_scene["learned"]-b
            results[name]["learned_minus_brier"] = float(d.mean())
            results[name]["difference_interval"] = bootstrap(d)
        out["recognition"][str(noise)] = results
        if noise == 1:
            main = probs
    return out,main,weights
