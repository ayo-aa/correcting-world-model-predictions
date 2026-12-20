"""Diagnose contact changes after scoring. These measurements are privileged.

Aperture spread uses all eight branches after execution. It is never available
to the deployed correction. The thresholds characterize disagreement between
finger measurements under an identical requested gripper sequence. A change
can reflect contact with any surface. It does not identify the correct grasp.
"""
from __future__ import annotations
from pathlib import Path
import argparse
import json
import numpy as np
from arm_branches import HORIZONS,PROBES,BASE
from arm_diagnostics import phase
from native_panel import load_data
from surface_analysis import sha


def derive(root,p,h):
    rows=[]
    for m in p.meta:
        with np.load(root/"arm"/(m["name"]+".npz"),allow_pickle=False) as f:
            sensor=f["sensor"][:,BASE,len(PROBES):,:HORIZONS.index(h)+1,-1]
            rows.append(np.ptp(sensor,axis=1))
    return np.concatenate(rows)


def strata(p,ix,cost,spread,level):
    group=p.group[ix]
    keys=np.unique(group)
    weight=1./np.bincount(group)[group]/len(keys)
    result={}
    for key,z in [("end",spread[:,-1]),("any",np.max(spread,axis=1))]:
        use=z>level
        n=int(use.sum())
        record=dict(n=n,eligible=len(ix),episodes=int(len(np.unique(group[use]))),
                    fraction=float(weight[use].sum()))
        if n and n<len(ix):
            for k,v in cost.items():
                total=np.sum(v*weight)
                burden=np.sum(v[use]*weight[use])
                record[k]=dict(share=float(burden/total) if total>0 else 0.,
                  above=float(burden/weight[use].sum()),below=float((total-burden)/weight[~use].sum()))
        result[key]=record
    return result


def run(root,out,h,reader):
    p=load_data(root/"audit")
    ix=np.flatnonzero(p.split!="pilot")
    spread=derive(root,p,h)[ix].astype(float)
    with np.load(root/"arm-limits"/f"h{h}.npz") as f:
        mask=f["mask"][ix]
        def mean(z):
            return (z*mask[...,None]).sum((1,2))/(mask.sum(1)*z.shape[-1])
        loss={k:mean(f[k][ix]) for k in ["zero","common","separate","unrestricted"]}
    if reader!="limits":
        with np.load(root/"coupling"/f"{reader}-{h}"/"sample.npz") as f:
            y=f["truth"]
            np.testing.assert_array_equal(f["ix"],ix)
            for k in ("raw_observed","raw_video","experience_video","experience","prior_video","free_video"):
                loss[k]=mean(np.linalg.norm(y-f[k],axis=-1))
    data={}
    for name in ("all",*np.unique(p.task)):
        keep=np.ones(len(ix),bool) if name=="all" else p.task[ix]==name
        costs={k:y[keep] for k,y in loss.items()}
        data[name]={str(t):strata(p,ix[keep],costs,spread[keep],t) for t in (.02,.05,.10,.15,.25)}
    out.mkdir(exist_ok=True,parents=True)
    data["code"]=sha(Path(__file__))
    (out/f"{reader}-{h}.json").write_text(json.dumps(data,allow_nan=False,indent=2)+"\n")
    np.savez_compressed(out/f"{reader}-{h}.npz",spread=spread,phase=phase(p,h)[ix],index=ix,**loss)
    for level,z in data["all"].items():
        r=z["end"]
        print(level,r["n"],round(r["fraction"],3),{k:round(r[k]["share"],3) for k in loss if k in r})


if __name__=="__main__":
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("root",type=Path)
    q.add_argument("out",type=Path)
    q.add_argument("--h",type=int,default=12)
    q.add_argument("--reader",choices=["limits","color","point"],default="limits")
    a=q.parse_args()
    run(a.root,a.out,a.h,a.reader)
