"""Analyze paired evaluations. Average fits inside tasks before resampling tasks."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import json

import numpy as np

from response_design import GROUPS, RECOMBINE, FIT, INTERPOLATE, ACTIONS
from transition_panel import Bank, sha

INTERVAL_SEED = 231795


def read(folder, part):
    files = sorted(folder.glob(f"*-{part}.npz"))
    trials = defaultdict(list)
    meta = {}
    for file in files:
        with np.load(file, allow_pickle=False) as d:
            for key in ("index","task","method","scene","tick","columns","source","plan_sha","program","reference"):
                if key in meta:
                    np.testing.assert_array_equal(d[key], meta[key])
                else:
                    meta[key]=d[key]
            for j,mode in enumerate(d["modes"]):
                k=str(d["fit"])+"/"+str(mode)
                values=d["results"][:,j].astype(np.float64)
                names=meta["columns"].tolist()
                values[values[:,names.index("movement_count")]==0,names.index("moving_effect_mm")]=np.nan
                trials[k].append((int(d["seed"]),values))
    data={}
    if not trials:
        raise FileNotFoundError("No paired evaluation found")
    for k,records in trials.items():
        seeds=[s for s,_ in sorted(records)]
        assert len(seeds)==len(set(seeds))
        data[k]=np.stack([a for _,a in sorted(records)],axis=0)
    if "known_delay/estimated" in data:
        np.testing.assert_array_equal(data["known_delay/estimated"], data["known_delay/match"])
    return meta,data


def scope(meta, groups=("bowl","stack"), worlds=RECOMBINE, source=None, method="nominal"):
    i,w,s=meta["index"].T
    valid=[k for g in groups for k in GROUPS[g]]
    take=(meta["method"][i]==method) & np.isin(meta["task"][i],valid) & np.isin(w,worlds)
    if source is not None:
        take &= np.isin(s,source)
    return take


def by_task(meta,take,items):
    """Return fit, task, metric. Layout and decision weights use available data."""
    idx=meta["index"][:,0]
    task=meta["task"][idx]
    scene=meta["scene"][idx]
    def avg(a,axis):
        n=np.isfinite(a).sum(axis)
        return np.divide(np.nansum(a, axis), n, out=np.full(n.shape, np.nan),where=n>0)
    groups=[]
    for label in sorted(set(task[take])):
        loc=take & (task==label)
        inner=[avg(items[:,loc & (scene==v)],1) for v in sorted(set(scene[loc]))]
        groups.append(avg(np.stack(inner),0))
    return np.stack(groups,1)


def paired(diff, repeats=100000):
    a=diff[np.isfinite(diff)]
    if not len(a):
        return {}
    rng=np.random.default_rng(INTERVAL_SEED)
    boot=a[rng.integers(len(a),size=(repeats,len(a)))].mean(1)
    return dict(mean=float(a.mean()), interval=np.quantile(boot,[.025,.975]).tolist(),
                tasks=len(a), lower=int((a < -1e-6).sum()), higher=int((a > 1e-6).sum()),
                values=a.tolist())


def fixed(meta, panel):
    """Score each precommitted action from execution only. No learned forecast."""
    i,w,s=meta["index"].T
    assert all((t,scene,method,tick)==k[:4] for t,scene,method,tick,k in zip(
        meta["task"],meta["scene"],meta["method"],meta["tick"],panel.meta,strict=True))
    d={k:v.numpy().astype(np.float64) for k,v in panel.data.items()}
    hand=d["prior_hand"][:,-1,4:7]
    objects=d["prior_obj"][:,-1]
    dist=np.linalg.norm(objects-hand[:,None],axis=-1)
    closest=np.where(d["mask"],dist,np.inf).argmin(-1)
    j=np.arange(len(d["hand"]))
    p=d["hand"][...,4:7]
    x=d["obj"][j,:,:,:,closest]
    # Metres to mm and equal weights for pinch and nearest movable object.
    cost=sum(500*np.linalg.norm(t-t[:,0:1,0:1],axis=-1).mean(-1) for t in (p,x))
    flags=d["flags"][...,0]
    original=flags[i,w,0]
    eligible=d["already"][i]==0
    return (cost[i,w], flags[i,w], eligible, original)


def report(meta, outcomes, take, panel=None, with_intervals=True):
    fields=meta["columns"].tolist()
    block={k:by_task(meta,take,a) for k,a in outcomes.items()}
    idx,w,s=meta["index"].T
    unique=take & (s==s[take][0])
    tasks=sorted(set(meta["task"][idx[take]]))
    layouts=set(zip(meta["task"][idx[take]], meta["scene"][idx[take]]))
    counts=dict(windows=len(set(idx[take])),cases=int(unique.sum()),layouts=len(layouts),tasks=tasks)
    values=next(iter(outcomes.values()))[0]
    eligible=values[:,fields.index("eligible")]>0
    change=values[:,fields.index("change_success")]>0
    counts.update(eligible=int((unique&eligible).sum()),change=int((unique&eligible&change).sum()),
                  change_windows=len(set(idx[unique&eligible&change])),
                  moving=int((unique & (values[:,fields.index("movement_count")]>0)).sum()))
    mean={k:dict(zip(fields,v.mean((0,1)).tolist(),strict=True)) for k,v in block.items()}
    fits={k:v.mean(1).tolist() for k,v in block.items()}
    across={k:v.mean(0).tolist() for k,v in block.items()}
    reference={}
    if panel is not None:
        cost, success, ok, original=fixed(meta,panel)
        assert np.array_equal(eligible, ok)
        np.testing.assert_allclose(cost[:,0],values[:,fields.index("original_mm")],atol=.00006)
        np.testing.assert_allclose(cost.min(-1),values[:,fields.index("best_mm")],atol=.00006)
        for a,name in enumerate(ACTIONS):
            reference[name]=dict(recovery_mm=float(by_task(meta,take,cost[None,:,a:a+1]).mean()),
                        success=int(success[unique&ok,a].sum()),
                        wins=int(((success[:,a]>original)&unique&ok).sum()),
                        losses=int(((success[:,a]<original)&unique&ok).sum()),
                        first_min=int(((cost.argmin(1)==a)&unique).sum()))
        counts["possible_success"]=int(success[unique&ok].max(1).sum())
        for k,v in outcomes.items():
            choice=v[:,:,fields.index("chosen")].astype(int)
            selected=success[np.arange(len(success)),choice]
            np.testing.assert_array_equal(selected,v[:,:,fields.index("success")])
            measured=cost[np.arange(len(success)),choice]
            np.testing.assert_allclose(measured,v[:,:,fields.index("recovery_mm")],atol=.00006)
            for name,stat in (("wins",selected>original),("losses",selected<original),("attained",selected)):
                mean[k][name]=float(stat[:,ok&take].mean()*counts["eligible"])
            mean[k]["actions"]=np.bincount(choice[:,take].ravel(), minlength=4).tolist()
    contrasts={}
    if with_intervals and "gru/match" in block:
        for tag,v in block.items():
            if tag=="gru/match": continue
            diff=block["gru/match"].mean(0)-v.mean(0)
            contrasts[tag]={k:paired(diff[:,fields.index(k)]) for k in
                    ("object_mm","pinch_mm","effect_mm","moving_effect_mm","event_brier","recovery_mm")}
    return dict(counts=counts,columns=fields,results=mean,averages=across,fits=fits,paired=contrasts,fixed=reference)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset",type=Path)
    p.add_argument("evaluations",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    meta,data=read(a.evaluations,"all")
    panel=Bank([a.dataset], {"bowl","stack","stress"},"cpu")
    comparisons=dict(primary={},stable=dict(worlds=[0]),familiar=dict(worlds=FIT),grid=dict(worlds=range(9)),
                     intermediate=dict(worlds=INTERPOLATE),stress=dict(groups=("stress",)),
                     repeated=dict(method="cross"))
    document={k:report(meta,data,scope(meta,**opts),panel,k=="primary") for k,opts in comparisons.items()}
    document["plan"]=str(meta["plan_sha"])
    if str(meta["plan_sha"]) != sha(Path(__file__).with_name("RESPONSE_EVALUATION.md")):
        raise ValueError("Changed evaluation plan")
    for row in (a.evaluations/"results.sha256").read_text().splitlines():
        value,name=row.split()
        if Path(name).name!=name or value!=sha(a.evaluations/name):
            raise ValueError("Changed forecast array")
    with a.output.open("x") as f:
        json.dump(document,f,indent=2,allow_nan=False)
        f.write("\n")
