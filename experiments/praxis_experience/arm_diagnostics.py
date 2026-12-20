"""Identify which command phases contribute most to counterfactual error.

Use only the measured starting gripper and planned commands to assign a phase.
A closure request need not result in a grasp. The groups are descriptive and
do not use the simulated action effects to classify the state.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from native_panel import load_data
from native_readout import uncertainty
from surface_analysis import sha

PHASES=("open","closing","closed","opening")


def phase(p,h,threshold=.35):
    start=p["hand0"][:,7]>=threshold
    grip=p["commands"][:,:h,-1].clip(0,1)
    return np.where(start,np.where(grip.min(1)<.2,3,2),np.where(grip.max(1)>.5,1,0))


def analysis(p,ix,losses,h,threshold=.35):
    tag=phase(p,h,threshold)[ix]
    groups=p.group[ix]
    names=np.unique(groups)
    n=np.bincount(groups)[groups]
    weights=1./n/len(names)
    assert abs(weights.sum()-1.)<1.e-7
    seeds=np.array([p.meta[g]["scene"] for g in names])
    result={}
    for category in (*PHASES,"transition","stable","all"):
        if category=="transition":use=np.isin(tag,(1,3))
        elif category=="stable":use=np.isin(tag,(0,2))
        elif category=="all":use=np.ones(len(ix),bool)
        else:use=tag==PHASES.index(category)
        r=dict(count=int(use.sum()),weight=float(weights[use].sum()))
        if use.any():
            for key,val in losses.items():
                full=np.sum(val*weights)
                contribution=np.sum(val[use]*weights[use])
                r[key]=dict(mean=float(contribution/r["weight"]),
                    share=float(contribution/full) if full>0. else None)
            if "experience" in losses:
                for a,b in [("prior","experience"),("prior_video","experience_video"),
                            ("experience","experience_video"),("experience_video","residual"),
                            ("free_video","experience_video")]:
                    d=losses[a]-losses[b]
                    totals=np.array([(d[groups==g]*use[groups==g]).mean() for g in names])
                    r[a+"-to-"+b]=dict(gain=float(np.sum(d[use]*weights[use])/r["weight"]),
                        contribution=uncertainty(seeds,totals))
        result[category]=r
    return result


def summarize(root,out,h,reading):
    p=load_data(root/"audit")
    ix=np.flatnonzero(p.split!="pilot")
    with np.load(root/"arm-limits"/f"h{h}.npz") as limits:
        mask=limits["mask"][ix]
        def mean(x):
            return (x*mask[...,None]).sum((1,2))/(mask.sum(1)*x.shape[-1])
        loss={k:mean(limits[k][ix]) for k in ["zero","common","separate","unrestricted"]}
    if reading!="limits":
        with np.load(root/"coupling"/f"{reading}-{h}"/"sample.npz") as d:
            np.testing.assert_array_equal(ix,d["ix"])
            np.testing.assert_array_equal(mask,d["mask"])
            y=d["truth"]
            for key in ("experience","experience_video","prior","prior_video","residual",
                         "free","free_video","raw_observed","raw_video","wrong"):
                loss[key]=mean(np.linalg.norm(d[key]-y,axis=-1))
            assert np.all(loss["common"]<=loss["experience_video"]+1.e-5)
    results={str(th):analysis(p,ix,loss,h,th) for th in (.3,.35,.4)}
    results.update(code=sha(Path(__file__)),h=h,sensor=reading)
    out.mkdir(exist_ok=True)
    (out/f"{reading}-{h}.json").write_text(json.dumps(results,allow_nan=False,indent=2)+"\n")
    for k,v in results["0.35"].items():
        print(k,v["count"],{key:round(v[key]["mean"],3) for key in loss},
              round(v["common"]["share"],4),flush=True)


if __name__=="__main__":
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("root",type=Path)
    q.add_argument("out",type=Path)
    q.add_argument("--h",type=int,default=12)
    q.add_argument("--sensor",choices=["limits","color","point"],default="limits")
    a=q.parse_args()
    summarize(a.root,a.out,a.h,a.sensor)
