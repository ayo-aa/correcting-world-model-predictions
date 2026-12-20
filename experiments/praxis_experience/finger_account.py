"""Account for a pair's final 3D displacement difference, step by step.

Each interval has one of four types, based only on the sampled pad codes at
its ends. Project each contribution onto the actual final difference to make
it additive. Opposing contributions have negative signs. Use this diagnostic
only for interpretation. It requires privileged future outcomes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

import finger_study as study
from finger_response import integrate
from motion_sensitivity import vector
from partial_execution import sha
from response_score import grouped

STAGES=("both","transition","partial","absent")
PARTS=("command",)+STAGES
TIMES=(0.,2.,5.,10.)
KEYS=("magnitude","coupling_error","active","same","middle","end","delayed")+PARTS
DRAWS=20000


def pair(x):
    if x.shape[1]==23:
        left=7
    elif x.shape[1]==25:
        left=13
    else:
        raise ValueError("Require a matched grip design")
    return np.stack([x[:,left:left+6],x[:,left+6:left+12]],axis=2)


def account(p,trace):
    measured=pair(trace.movement)
    command=pair(p.paths["request"])
    np.testing.assert_array_equal(command[:,:,0],command[:,:,1])
    pad=pair(trace.pads&3)
    held=pad==3
    diff=held[:,:,1]!=held[:,:,0]
    if diff[:,:,0].any() or (measured[:,:,:,0]!=0.).any():
        raise ValueError("Trials must begin from a common physical state")
    both=held[...,:-1]&held[...,1:]
    transition=held[...,:-1]!=held[...,1:]
    partial=(~both&~transition)&((pad[...,:-1]!=0)|(pad[...,1:]!=0))
    absent=(pad[...,:-1]==0)&(pad[...,1:]==0)
    states=np.stack((both,transition,partial,absent),axis=-1)
    np.testing.assert_array_equal(states.sum(-1),1)
    w=.5*(held[...,1:].astype(float)+held[...,:-1])
    u=np.diff(command,axis=-2,prepend=np.zeros_like(command[...,:1,:]))
    estimated=w[...,None]*u
    miss=np.diff(measured,axis=-2)-estimated
    total=np.einsum("ijltk,ijltu->ijlku",states.astype(float),miss)
    pieces=np.concatenate((estimated.sum(-2)[...,None,:],total),axis=-2)
    components=pieces[:,:,1]-pieces[:,:,0]
    direct=measured[:,:,1,-1]-measured[:,:,0,-1]
    np.testing.assert_allclose(components.sum(-2),direct,atol=1.e-8)
    truth=(trace.pads&3)==3
    oracle=vector(integrate(p,truth[:,:,1:],truth[:,:,:1]))
    np.testing.assert_allclose(components[:,:,0],oracle,atol=1.e-8)
    distance=np.linalg.norm(direct,axis=2)
    unit=direct/np.where(distance>0.,distance,1.)[...,None]
    direction=(components*unit[:,:,None,:]).sum(-1)
    np.testing.assert_allclose(direction.sum(2),distance,atol=1.e-8)
    last=np.where(held,np.arange(13),0).max(-1)
    delayed=(held[:,:,0,0]&~held[:,:,:,12].any(-1)&(last[:,:,1]!=last[:,:,0]))
    return dict(magnitude=distance,coupling_error=np.linalg.norm(direct-oracle,axis=-1),
                active=np.ones_like(distance),same=~diff.any(-1),
                middle=diff.any(-1)&~diff[:,:,-1],end=diff[:,:,-1],delayed=delayed,
                **{k:direction[:,:,i] for i,k in enumerate(PARTS)})


def summary(q,table,threshold):
    ok=table["magnitude"]>threshold
    labels,x=grouped(q,np.column_stack([(table[k]*ok).mean(1) for k in KEYS]))
    means=x.mean(0)
    cases=means[KEYS.index("active")]
    names=("active","same","middle","end","delayed")
    counts={k:int(np.sum(table[k]*ok)) for k in names}
    assert counts["same"]+counts["middle"]+counts["end"]==counts["active"]
    report={"pairs":int(ok.size),"states":int(ok.any(1).sum()),"counts":counts,
            "weighted_prevalence":float(cases),"groups":labels.tolist()}
    if not ok.any():
        return report
    report["mm"]={k:float(m/cases) for k,m in zip(KEYS,means,strict=True)}
    idx=[KEYS.index(k) for k in PARTS]
    shares=means[idx]/means[0]
    rng=np.random.default_rng(91842)
    n=len(labels)
    draws=rng.multinomial(n,np.ones(n)/n,size=DRAWS)
    sample=np.einsum("ij,jk->ik",draws,x)
    valid=sample[:,0]>0
    ratio=sample[valid][:,idx]/sample[valid,:1]
    band=np.percentile(ratio,[2.5,97.5],axis=0).T
    report["share"]={k:dict(value=float(t),interval=b.tolist()) for k,t,b in zip(PARTS,shares,band,strict=True)}
    report["defined"]=int(valid.sum())
    report["pooled"]={k:float(table[k][ok].mean()) for k in KEYS}
    return report


def run(root,phase):
    plan=study.plan(root)
    p=root/"feedback/timing/account.json"
    cfg=dict(timing=plan,code=sha(__file__),parts=PARTS,thresholds=TIMES,draws=DRAWS,
             description="Decompose each final difference along its own measured direction. "
             "The commanded part uses perfect two-pad timings. Split the residual by the end states "
             "of each interval on each branch and subtract the two. The result is an identity. "
             "Recorded pad status at a control step leaves intervening physics unobserved.",
             inference="Normalize a grouped sum of signed contributions by the grouped sum of lengths. "
             "Only draws with nonzero denominator define the ratio. Report raw counts separately. "
             "Thresholds condition on measured outcomes and serve as diagnostics.")
    text=json.dumps(cfg,indent=2,sort_keys=True)+"\n"
    if not p.exists():
        p.write_text(text)
    if p.read_text()!=text:
        raise ValueError("Modified accounting method")
    if phase=="plan":
        print(sha(p))
        return
    _,_,q=study.data(root,phase)
    out= root/"feedback/timing"/phase
    if phase=="held" and (len(q["scene"])!=384 or len(set(q["task"]))!=16):
        raise ValueError("Finish evaluation first")
    results=dict(plan=sha(p))
    for k,x in [("small",study.gentle_data.dataset(root,phase,q)),("large",q)]:
        tr=study.records.load(root,x,k)
        parts=account(study.audit.proposal(x),tr)
        np.testing.assert_allclose(parts["magnitude"],np.linalg.norm(vector(x["displacement"]),axis=-1))
        results[k]={str(t):summary(x,parts,t) for t in TIMES}
        for t,r in results[k].items():
            print(k,t,r["counts"],{key:round(v["value"],3) for key,v in r.get("share",{}).items()})
    out.mkdir(exist_ok=True)
    (out/"account.json").write_text(json.dumps(results,allow_nan=False,indent=1)+"\n")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("phase",choices=("plan","pilot","source","held"))
    args=ap.parse_args()
    run(args.root,args.phase)
