"""Quantify how separation evolves after finger contact ends in both trials.

Track the moment after the last simultaneous or single-finger touch in either
replay. A difference in Euclidean lengths measures further separation. A
signed projection on the actual final difference also accounts for rotation.
Both use complete trajectories and are available only to the evaluator.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import finger_resolution as study
from partial_execution import sha
from response_data import subset


def plan(root):
    output=root/"feedback/timing/last_contact.json"
    spec=dict(resolution=study.design(root)[0],code=sha(__file__),
              method="At the first instant after the final touching sample on either path, measure "
                     "separation and the amount it subsequently changed in the final direction. "
                     "Pairs still touching at the last step contribute zero additional separation. "
                     "Assign no later contribution to pairs that never touch.",
              tests="Use either finger, then any robot geometry. Inspect both source tasks separately, "
                    "remove the largest difference, and vary the threshold from zero to 10 mm.",
              caution="Current H100 tasks are exploratory. The example with scene 2205 informed this analysis. "
                      "Neither association nor physical decomposition identifies effects of a new intervention.")
    text=json.dumps(spec,indent=2,sort_keys=True)+"\n"
    if not output.exists():
        output.write_text(text)
    if output.read_text()!=text:
        raise ValueError("Different end-of-contact analysis")
    return sha(output)


def after(obj,codes,mask=3):
    if obj.shape!=codes.shape+(3,) or codes.ndim!=4 or codes.shape[2]!=2 or mask not in (3,11):
        raise ValueError("Match all positions to pad or robot touch codes")
    times=np.arange(obj.shape[3])
    any_touch=((codes&mask)!=0).any(2)
    stop=np.where(any_touch,times,-1).max(-1)
    seen=stop>=0
    free=seen&(stop<times[-1])
    tick=np.where(free,stop+1,times[-1])
    i,j=np.indices(tick.shape)
    diff=1000.*study.difference(obj)
    np.testing.assert_allclose(diff[:,:,0],0.,atol=1.e-8)
    split=diff[i,j,tick]
    before=study.norm(split)
    final=diff[:,:,-1]
    dist=study.norm(final)
    direction=final/np.where(dist>0.,dist,1.)[...,None]
    signed=((final-split)*direction).sum(-1)
    extra=dist-before
    if np.any(extra>signed+1.e-8):
        raise ValueError("Check the projection identity")
    return dict(final=dist,start=before,later=extra,signed=signed,free=free,seen=seen,
                tick=tick,interval=(times[-1]-tick)/510.,larger=extra>0.,majority=extra>dist*.5)


def summarize(q,r,limit=5.,trim=False):
    ok=r["final"]>limit
    if trim:
        ok[np.unravel_index(np.argmax(r["final"]),ok.shape)]=False
    cases=ok&r["free"]
    out=dict(pairs=int(ok.sum()),starts=int(ok.any(-1).sum()),ended=int(cases.sum()),
             never=int((ok&~r["seen"]).sum()),larger=int((ok&r["larger"]).sum()),
             majority=int((ok&r["majority"]).sum()))
    if not ok.any():
        return out
    for k in ("start","final","later","signed","interval"):
        out[k]=float(r[k][ok].mean())
    for k in ("later","signed"):
        x=np.column_stack([(ok*r[v]).mean(1) for v in ("final",k)])
        avg,draw=study.bootstrap(q,x)
        positive=draw[:,0]>0.
        out[k+"_fraction"]=study.interval(avg[1]/avg[0],draw[positive,1]/draw[positive,0])
        out[k+"_fraction"]["defined"]=int(positive.sum())
    return out


def run(root,phase):
    spec=plan(root)
    if phase=="plan":
        print(spec)
        return
    _,s,ref=study.design(root)
    _,_,large=study.study.data(root,phase)
    q=study.study.gentle_data.dataset(root,phase,large)
    _,obj,_,codes,jobs=study.read(root,q,s,ref)
    results=dict(plan=spec,jobs=jobs)
    for label,mask in [("pads",3),("robot",11)]:
        r=after(obj,codes,mask)
        rows={str(t):summarize(q,r,t) for t in study.THRESHOLDS}
        rows["omit-largest"]=summarize(q,r,5.,True)
        for name in np.unique(q["task"]):
            i=q["task"]==name
            rows[str(name)]=summarize(subset(q,i),{k:v[i] for k,v in r.items()})
        print(phase,label,rows["5.0"],flush=True)
        results[label]=rows
    (root/"feedback/timing"/phase/"tail.json").write_text(json.dumps(results,allow_nan=False,indent=1)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("phase",choices=("plan","pilot","source"))
    args=parser.parse_args()
    run(args.root,args.phase)
