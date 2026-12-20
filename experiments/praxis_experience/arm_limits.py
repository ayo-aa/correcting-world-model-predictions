"""Bound the effect errors achievable by a scalar object-to-tool model.

The retrospective minima below use all eight true outcomes. They quantify a
representational limitation even if the learner could perfectly select its
coefficient. No retrospective quantity enters any operational predictor.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import numpy as np
from arm_data import prepare
from arm_branches import BASE,PROBES
from arm_coupling import tool
from arm_learning import delta
from arm_protocol import H
from native_readout import uncertainty
from surface_analysis import sha


def discrepancy(obj,tool_change,k):
    return np.linalg.norm(obj-tool_change*k[...,None],axis=-1)


def optimum(obj,tool_change):
    """Minimize convex mean vector error over a common bounded coefficient."""
    left=np.zeros(obj.shape[:-2]+(1,))
    right=np.ones_like(left)
    for _ in range(47):
        a=left+(right-left)/3.
        b=right-(right-left)/3.
        upper=(discrepancy(obj,tool_change,a).sum(-1,keepdims=True)>
               discrepancy(obj,tool_change,b).sum(-1,keepdims=True))
        left=np.where(upper,a,left)
        right=np.where(upper,right,b)
    k=.5*(left+right)
    return k,discrepancy(obj,tool_change,k)


def limits(obj,q):
    energy=np.square(q).sum(-1)
    coeff=(q*obj).sum(-1)/np.maximum(1.e-12,energy)
    relaxed=discrepancy(obj,q,coeff)
    single=discrepancy(obj,q,coeff.clip(0.,1.))
    k,common=optimum(obj,q)
    assert np.all(np.mean(single,-1)<=np.mean(common,-1)+1.e-6)
    assert np.all(relaxed<=single+1.e-6)
    return dict(zero=np.linalg.norm(obj,axis=-1),common=common,
           separate=single,unrestricted=relaxed),k


def load_hand(root,p,h):
    read=[]
    for m in p.meta:
        with np.load(root/"arm"/(m["name"]+".npz")) as data:
            read.append(data["sensor"][:,BASE,len(PROBES):,p.index(h),:3])
    return delta(np.concatenate(read).astype(float))*1000.


def info(p,mask,valid,reverse,major,qty):
    # Equal weight per call, grouped by recording, paired by scene.
    label=p.group[valid]
    groups=np.unique(label)
    seeds=np.asarray([p.meta[g]["scene"] for g in groups])
    object_live=mask[valid]
    rev=reverse[valid]
    high=major[valid]
    result={}
    def by_episode(loss):
        avg=((loss*object_live[...,None]).sum((1,2))/(object_live.sum(1)*loss.shape[-1]))
        return np.array([avg[label==g].mean() for g in groups])
    for key,y in qty.items():
        a=y[valid]
        mean=by_episode(a)
        relevant=by_episode(a[:,:,:3]*rev)
        spatial=by_episode(a[:,:,:3])
        result[key]=dict(error=uncertainty(seeds,mean),spatial_error=uncertainty(seeds,spatial),
               reversal_contribution=uncertainty(seeds,relevant),
               spatial_fraction=float(relevant.sum()/spatial.sum()) if spatial.sum()>1.e-10 else 0.)
    result.update(episodes=len(groups),decisions=int(np.sum(valid)),
              comparisons=int(object_live.sum()*3),reversals=int(rev.sum()),
              decisions_with_reversal=int(rev.any((1,2)).sum()),
              episodes_with_reversal=int(np.unique(label[rev.any((1,2))]).size),
              directional_response=int(high.sum()),reversed_by_axis=rev.sum((0,1)).tolist(),
              reversed_rate=uncertainty(seeds,by_episode(rev)))
    return result


def run(root,out,h):
    t=prepare(root,h)
    p=t.p
    movement=tool(t.arm[:,len(PROBES):,h-1])
    actual=delta(np.moveaxis(t.y[:,BASE],1,2))
    command=1000.*delta(movement)[:,None]
    measured=load_hand(root,p,h)
    score,k=limits(actual,command)
    # At least a 5 mm object response and at least a 12 mm positive hand
    # response along the commanded axis. The clock change is separate.
    aligned=np.diagonal(actual[:,:,:3],axis1=-2,axis2=-1)
    hand=np.diagonal(measured[:,:3],axis1=-2,axis2=-1)
    certain=t.mask[...,None]&(hand[:,None]>=12.)
    scenarios={"all":p.split!="pilot","held_out":p.split=="eval","pilot":p.split=="pilot"}
    for name in np.unique(p.task):scenarios[name]=(p.task==name)&(p.split!="pilot")
    report=dict(horizon=h,code=sha(Path(__file__)),treatment="nominal",
           insufficient_hand=int(((hand<12.)&(p.split[:,None]!="pilot")).sum()),levels={})
    for level in (1.,3.,5.,10.):
        opposite=certain&(aligned<=-level)
        strong=certain&(np.abs(aligned)>=level)
        r={s:info(p,t.mask,x,opposite,strong,score) for s,x in scenarios.items()}
        report["levels"][str(int(level))]=r
    out.mkdir(exist_ok=True)
    (out/f"h{h}.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    np.savez_compressed(out/f"h{h}.npz",hand=hand,projection=aligned,alpha=k,valid=certain,
                        mask=t.mask,**score)
    v=report["levels"]["5"]["all"]
    print(h,v["episodes"],v["decisions"],v["comparisons"],v["reversals"],
               v["decisions_with_reversal"],v["common"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--h",type=int,nargs="+",default=[H,3,6,18])
    a=parser.parse_args()
    for h in a.h:run(a.root,a.out,h)
