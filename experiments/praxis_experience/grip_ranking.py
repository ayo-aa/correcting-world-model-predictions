"""Separate choosing a promising stored position from choosing a test there.

The evaluator lists eligible starting states for each episode and the same
six candidate directions per state. The proposals are available up front.
This retrospective choice uses resets and cannot be deployed as an online
exploration policy without an equivalent way to revisit starting positions.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

import grip_pairs_study as parent
from motion_sensitivity import vector
from partial_execution import sha

TIE=1.e-10
MODELS=("random","gate","fall","endpoints","geometry-direct","geometry-mixture",
        "geometry","video","truth")
PAIRS=tuple(("geometry",v) for v in MODELS if v!="geometry")


def plan(root):
    dest=root/"feedback/pair-response/ranking.json"
    cfg=dict(parent=parent.plan(root),code=sha(__file__),threshold=parent.learn.LIMIT,tie=TIE,
        selection="Compare uniform assignment, fixed movement rules, fitted XYZ effects, and predicted "
                  "probability of an effect over 5 mm. The evaluator may also use the realized event.",
        split="First choose one position within a task and layout using mean score over six directions, "
              "then average over directions. Independently choose one direction per supplied position. "
              "Also combine the two choices. Average all ties.",
        checks="Reuse position means as probability forecasts for all six movements, then calculate "
               "within-position improvement in squared probability error. Break ties evenly in rankings.",
        inference="Average results across episodes. Resample shared layout IDs and training assignments. "
                  "For the additional tasks aggregate source proposals within each task and layout first, "
                  "then resample whole tasks. The source comparisons are exploratory.",methods=MODELS)
    text=json.dumps(cfg,indent=2,sort_keys=True)+"\n"
    if not dest.exists():
        dest.write_text(text)
    if dest.read_text()!=text:
        raise ValueError("Different ranking study")
    return sha(dest)


def choose(x):
    if not np.isfinite(x).all():
        raise ValueError("Missing ranking input")
    eligible=x>=x.max(axis=-1,keepdims=True)-TIE
    return eligible/eligible.sum(-1,keepdims=True)


def compare(q,score,size):
    if (score.shape!=size.shape or score.shape!=(len(q["task"]),6) or
        not np.isfinite(size).all() or np.any(size<0.)):
        raise ValueError("Compare six new movements in each eligible situation")
    event=(size>parent.learn.LIMIT).astype(float)
    p=choose(score)
    blind=score.mean(1,keepdims=True)
    output={"brier":np.mean((score-event)**2,axis=1),
            "pooled":np.mean((blind-event)**2,axis=1),
            "probability_gain":np.mean((blind-event)**2-(score-event)**2,axis=1)}
    a=score[:,:,None]-score[:,None,:]
    w=event[:,:,None]*(1.-event[:,None,:])
    ranking=(a>TIE)+.5*(np.abs(a)<=TIE)
    output["opportunities"]=w.sum((1,2))
    output["correct"]=(ranking*w).sum((1,2))
    labels=sorted(set(zip(q["task"],q["scene"],strict=True)))
    for suffix,y in [("",event),("_mm",size)]:
        baseline=y.mean(1)
        actual=(p*y).sum(1)
        select=np.zeros(len(y))
        combined=np.zeros_like(select)
        for task,scene in labels:
            i=(q["task"]==task)&(q["scene"]==scene)
            pick=choose(blind[i,0])
            select[i]=np.sum(pick*baseline[i])
            combined[i]=np.sum(pick*actual[i])
        vals=dict(start=select,direction=actual,both=combined,base=baseline,
                  gain_start=select-baseline,gain_direction=actual-baseline,
                  gain_both=combined-baseline)
        output.update({k+suffix:v for k,v in vals.items()})
    return output


def run(root,phase):
    spec=plan(root)
    if phase=="plan":
        print(spec)
        return
    folder=root/"feedback/pair-response"/phase
    _,_,large=parent.f.data(root,phase)
    for k,q in [("small",parent.f.gentle_data.dataset(root,phase,large)),("large",large)]:
        if phase=="held" and (len(q["scene"])!=384 or len(set(q["task"]))!=16):
            raise ValueError("Require full evaluation")
        size=parent.mm(vector(q["displacement"]))
        with np.load(folder/(k+".npz"),allow_pickle=False) as f:
            assert str(f["design"])==parent.plan(root)
            np.testing.assert_array_equal(f["seeds"],parent.SEEDS)
            for v in ("task","scene","call","cell"):
                np.testing.assert_array_equal(f[v],q[v])
            rank=dict(random=np.zeros_like(size[None]),truth=(size[None]>parent.learn.LIMIT).astype(float))
            for m in MODELS:
                if m in rank:
                    continue
                rank[m]=f["prob_"+m] if m in ("geometry","video") else parent.mm(f["move_"+m])
        records={}
        for key,pred in rank.items():
            values=[]
            for s in pred:
                row=compare(q,s,size)
                # Threshold the purely geometric scores only for probability checks.
                if key not in ("random","truth","geometry","video"):
                    binary=compare(q,(s>parent.learn.LIMIT).astype(float),size)
                    for field in ("brier","pooled","probability_gain"):
                        row[field]=binary[field]
                values.append(row)
            records[key]=values
        scores,units=parent.f.audit.aggregate(q,records,len(parent.SEEDS),PAIRS)
        varies=np.ptp((size>parent.learn.LIMIT).astype(int),axis=1)>0
        stats=dict(design=spec,units=units.tolist(),scores=scores,variable=int(varies.sum()),
                  histogram=np.bincount((size>parent.learn.LIMIT).sum(1),minlength=7).tolist())
        (folder/(k+"-rank.json")).write_text(json.dumps(stats,indent=1,allow_nan=False)+"\n")
        print(phase,k,stats["histogram"])
        for key in ("random","geometry","video","truth"):
            print(key,*[round(scores[key][m]["mean"],6) for m in ("start","direction","both","probability_gain")])


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("phase",choices=("plan","pilot","source","held"))
    args=ap.parse_args()
    run(args.root,args.phase)
