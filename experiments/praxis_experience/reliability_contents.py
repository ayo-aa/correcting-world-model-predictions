"""Test the information in a proposal against a calibrated hand geometry baseline.

Condition on both current cameras, the full known camera calibration and
each visible color's position relative to the moving gripper. Separate
the overall amount of image change from object movement size and direction.
Record error by horizon and by task, with the established weighting.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from practice_effect import screen_paths, gaussian, norm, IDX
from reliability_objects import (features, permitted, change, observations, information, read, weights,
                                 source, part, PROFILES, plan as original, algorithm,
                                 summarize, group_matrix, sha, TIMES)
from loop_plan import ORIGINS

VARIANTS = ("basic","original","geometry","image","amount","vector","object")
PAIRS = (("original","basic"),("geometry","basic"),("image","geometry"),("amount","geometry"),
         ("vector","amount"),("object","geometry"),("object","amount"),("object","vector"),
         ("object","original"))


def plan(root):
    record = dict(parent=original(root),code=sha(__file__),projection=sha(Path(__file__).with_name("practice_effect.py")),
        fit=VARIANTS, comparisons=PAIRS, horizons=TIMES,
        goal="Check the incremental use of Praxis visual motion when commands include calibrated geometry. "
             "Compare Euclidean displacement error in pixels on the exploratory source-task test episodes.",
        geometry="Supply current object centers, start and future projections of the commanded pinch point, "
                 "object-to-hand distance, closest approach, grip and projected movement gated by proximity.",
        information="Augment this baseline with mean image change, per-object movement magnitude, "
                    "matched displacement vectors, or the original full detector features.",
        controls="Replicate the original direct fits. Inspect both tasks and all horizons separately. "
                 "Run both detector settings. Exclude all simulator body positions from inputs.")
    path=root/"reliability-analysis/contents-plan.json"
    content=json.dumps(record,indent=2,sort_keys=True)+"\n"
    if not path.exists():
        path.write_text(content)
    if path.read_text()!=content:
        raise ValueError("Changed study")
    return sha(path)


def calibrated(hand,command,now):
    """Return geometry using only available observation and commands."""
    n=len(now)
    start,tip,closure,g=screen_paths(hand,command[:,None,:15])
    tip=tip[:,0]
    center=now[...,1:3]
    visible=now[...,0:1]>0.
    width=np.clip(2.*norm(now[...,4:6]),4.,21.)
    relative=start[:,None]-center
    path=tip[:,None]-center[:,:,None]
    movement=tip-start[:,None]
    d=norm(relative)
    closest=norm(path).min(-1)
    near=gaussian(d,width+3.)
    def spread(x):
        return np.broadcast_to(x[:,None],(n,3,*x.shape[1:]))
    def join(*args):
        return np.concatenate([x.reshape(n,3,-1) for x in args],axis=2)
    trace=movement[:,IDX]
    out=join(relative,d,closest,width,near,d/width,closest/width,
             d*closure[:,None],near*closure[:,None],near[:,:,None]*g[:,0][:,None,IDX],
             path[:,:,IDX],norm(path[:,:,IDX]),spread(trace),
             spread(trace)*near[:,:,None,None],
             spread(trace)*(near*closure[:,None])[:,:,None,None])
    return out*visible


def inputs(x,now,pred):
    n=len(now)
    f=features(x)
    old=information(now,pred,f)
    base=old["state"]
    geom=np.concatenate([base,calibrated(x["palm"],x["commands"],now)],axis=-1)
    displacement,seen=change(now,pred)
    def region(z):
        return z.swapaxes(1,2).reshape(n,3,-1)
    def plus(*args):
        return np.concatenate([geom,*args],axis=-1)
    amt=(region(norm(displacement)),region(seen))
    return dict(basic=base,original=old["visual"],geometry=geom,
        image=plus(np.broadcast_to(x["movement"].reshape(n,1,6),(n,3,6))),
        amount=plus(*amt),vector=plus(*amt,region(displacement)),
        object=plus(old["visual"][:,:,base.shape[2]:]))


def fit(train,test,w,measured,now):
    result={}
    for k in VARIANTS:
        u=train[k].reshape(len(w)*3,-1)
        v=test[k].reshape(len(now)*3,-1)
        pred=[]
        for j in range(3):
            mask=measured["tracked"][:,j]
            y=measured["actual"][:,j][mask]
            weight=np.broadcast_to(w[:,None],mask.shape)[mask]
            model=algorithm(u[mask.ravel()],y,weight)
            pred.append(model.predict(v).reshape(len(now),3,2))
        result[k]=np.stack(pred,axis=1)*(now[:,None,:,0:1]>0)
    return result


def result(test,truth,prediction):
    delta,length,include=truth
    observed=length>5.
    def fields(x):
        distance=norm(x-delta)
        def avg(z):
            return (z*include).sum((1,2))/include.sum((1,2))
        d=(distance*include).sum(2)/include.sum(2)
        return dict(mean=avg(distance),active=avg(observed),active_error=avg(distance*observed),
                    **{f"step{t}":d[:,j] for j,t in enumerate(TIMES)})
    records={k:fields(x) for k,x in prediction.items()}
    for a,b in PAIRS:
        records[a+"-"+b]={k:x-records[b][k] for k,x in records[a].items()}
    values={}
    for name in ("all",*ORIGINS):
        i=(test["task"]==name) if name!="all" else np.ones(len(test["task"]),bool)
        _,w=group_matrix(test["task"][i],test["scene"][i],test["scene"][i])
        values[name]=summarize({k:{j:x[i] for j,x in a.items()} for k,a in records.items()},w,True)
    return values


def run(root,phase):
    spec=plan(root)
    if phase=="plan":
        print(spec)
        return
    dataset=source(root)
    train,study=part(dataset,"train"),part(dataset,phase)
    for profile in range(len(PROFILES)):
        raw,_=read(root,train,profile,False)
        current,truth=read(root,study,profile,True)
        u=inputs(permitted(train),*raw[:2])
        x=inputs(permitted(study),*current[:2])
        pred=fit(u,x,weights(train),observations(raw),current[0])
        scores=result(study,truth,pred)
        folder=root/"reliability-analysis"
        check=json.loads((folder/f"objects-{phase}-{profile}.json").read_text())["all"]["metrics"]
        for k,t in (("basic","direct_no_video"),("original","direct")):
            np.testing.assert_allclose(scores["all"][k]["mean"],check[t]["euclidean"],atol=1.e-10)
        out=folder/f"contents-{phase}-{profile}.json"
        out.write_text(json.dumps(dict(spec=spec,profile=profile,scores=scores),allow_nan=False,indent=1)+"\n")
        print(profile,{k:round(row["mean"][0],4) for k,row in scores["all"].items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("phase",choices=("plan","pilot","eval"))
    args=p.parse_args()
    run(args.root,args.phase)
