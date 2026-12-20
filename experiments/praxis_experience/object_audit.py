"""Disaggregate the action-effect score by the number of movable objects.

The primary protocol averages over every movable object. The peg scene has
one. A stacking scene has three. Inspect two alternative summaries. The
first scores the object closest to the requested tool trajectory in the
starting image. If every detection is missing, fall back to equal weights.
The second scores the object with the largest true response to the alternatives.
This latter summary uses the outcomes only for evaluation.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from types import SimpleNamespace
from arm_data import prepare
from arm_protocol import TEST
from arm_learning import delta
from arm_score import read_fits,transport,distribution
from arm_coupling import episode_mean
from online_feedback import sensors
from image_tracks import read_colors
from native_readout import uncertainty
from surface_analysis import sha


def object_weights(masks,dist,valid,truth):
    """Return decision x condition x object x pair weights."""
    assert truth.ndim==5 and masks.shape==dist.shape==valid.shape
    base=masks/masks.sum(-1,keepdims=True)
    score=np.where(valid&masks,dist,1.e6)
    near=np.where((valid&masks).any(1,keepdims=True),distribution(score,False),base)
    # Maximize the error of predicting no difference at each comparison.
    peak=distribution(np.linalg.norm(truth,axis=-1).swapaxes(-1,-2),True).swapaxes(-1,-2)
    peak=peak*masks[:,None,:,None]
    peak=peak/peak.sum(2,keepdims=True)
    out=dict(all=base[:,None,:,None],visible_nearest=near[:,None,:,None],most_affected=peak)
    for a in out.values():np.testing.assert_allclose(a.sum(2),1.)
    return out


def reports(table,root,ix,y,models):
    p=table.p
    obs,dream=read_colors(p,root/"colors")
    _,_,vis,_,keep,_,f=sensors(p,table.h,obs,dream,0)
    np.testing.assert_array_equal(keep,table.mask)
    dist=f["cmd"][ix,:,-14]
    assert (dist>=0).all()
    samples=object_weights(table.mask[ix],dist,vis[ix],y)
    models["zero"]=np.zeros_like(y)
    diff={k:np.linalg.norm(pred-y,axis=-1) for k,pred in models.items()}
    result={}
    for item,weight in samples.items():
        row={}
        for name in ("all",*np.unique(p.task)):
            sel=np.ones(len(ix),bool) if name=="all" else p.task[ix]==name
            episodes=np.unique(p.group[ix][sel])
            seeds=np.array([p.meta[g]["scene"] for g in episodes])
            def measure(err):
                per=(err*weight).sum(2).mean((1,2))
                return episode_mean(SimpleNamespace(group=p.group[ix]),sel,per)
            v={k:measure(e) for k,e in diff.items()}
            s=dict(n=int(sel.sum()),no_detections=int(np.sum((~vis[ix].any(1))&sel)),
                error={k:float(d.mean()) for k,d in v.items()})
            for k0,k1 in [("experience_video","direct"),("experience","experience_video"),
                         ("prior_video","experience_video"),("experience_video","within_task")]:
                if k1 in v:s[k0+"_to_"+k1]=uncertainty(seeds,v[k0]-v[k1])
            row[name]=s
        result[item]=row
    return result


def main(root,out):
    tab=prepare(root,12)
    _,ix,pred=read_fits(tab,root/"arm-fit")
    _,idx,same=read_fits(tab,root/"arm-alt-same-12")
    np.testing.assert_array_equal(ix,idx)
    models={k:pred[k] for k in ("prior","prior_video","experience","experience_video","residual")}
    models.update(within_task=same["experience_video"],direct=transport(tab,ix,0))
    y=delta(np.moveaxis(tab.y[ix][:,TEST],2,3))
    r=reports(tab,root,ix,y,{k:z[...,:12].reshape(y.shape) for k,z in models.items()})
    result=dict(code=sha(Path(__file__)),novel=r)
    for method in ("point","color"):
        src=root/"coupling"/(method+"-12")/"sample.npz"
        with np.load(src) as f:
            models={k:f[k][:,None] for k in ("prior","prior_video","experience","experience_video","residual","raw_video")}
            models["direct"]=f["raw_observed"][:,None]
            result[method]=reports(tab,root,f["ix"],f["truth"][:,None],models)
    for k,d in result.items():
        if k=="code":continue
        for rule,v in d.items():
            e=v["all"]["error"]
            print(k,rule,{a:round(z,3) for a,z in e.items()})
    out.mkdir(exist_ok=False)
    (out/"results.json").write_text(json.dumps(result,allow_nan=False,indent=2)+"\n")


if __name__=="__main__":
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("root",type=Path)
    q.add_argument("out",type=Path)
    args=q.parse_args()
    main(args.root,args.out)
