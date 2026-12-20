"""Score the frozen 2 x 2 test and simple physical and fixed decision policies.

Each simulated branch has equal weight within a decision. All eligible
decisions have equal weight within an episode. Paired resampling keeps both
tasks from the same scene identifier together. The 16 original episodes are
reused across diagnostics. Treat the intervals as exploratory.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import numpy as np

from arm_data import prepare,lag_error
from arm_learning import delta
from arm_branches import QUERY,PROBES
from arm_protocol import TEST,KNOWN,CONTRASTS,INTERACTION,PAIRS,DEADBAND
from native_readout import uncertainty
from image_tracks import project
from surface_analysis import sha


def read_fits(table,folder):
    spec=json.loads((folder/"design.json").read_text())
    for name,digest in spec["source"].items():
        if sha(Path(__file__).with_name(name))!=digest:raise ValueError(name)
    ix=np.flatnonzero(table.p.split==("pilot" if spec["small"] else "eval"))
    pred={}
    for key in spec["modes"]:
        runs=[]
        for seed in spec["seeds"]:
            file=folder/f"{spec['scope']}-{key}-p{spec['probe']}-{seed}.npz"
            with np.load(file,allow_pickle=False) as f:
                for k in ("scope","probe","trees","small","h"):np.testing.assert_equal(f[k].item(),spec[k])
                np.testing.assert_array_equal(f["index"],ix)
                np.testing.assert_array_equal(f["kept"],table.mask[ix])
                assert str(f["mode"])==key and int(f["seed"])==seed
                assert f["pred"].shape==(len(ix),len(TEST),3,20)
                runs.append(f["pred"].astype(float))
        pred[key]=np.mean(runs,axis=0)
        assert np.isfinite(pred[key]).all()
    return spec,ix,pred


def transport(table,ix,probe):
    """Approximate a grasp by projecting measured object motion onto tool motion.

    Each object inherits a fraction of the change in command. Estimate the
    fraction with a nonnegative regression in two image coordinates. Estimate
    the arm delay from robot measurements. Simulator world labels stay hidden.
    """
    tr=table.trial
    n=len(ix)
    r=np.repeat(ix,len(TEST))
    w=np.tile(TEST,n)
    delay=np.linalg.norm(lag_error(tr,r,w,probe),axis=3).mean(1).argmin(-1)
    hand=tr.readings[r,w,probe,-1,:3]
    movement=hand-tr.start[r]
    projected=project(hand)-project(tr.start[r])
    observed=tr.marker[r,w,probe]
    scale=np.einsum("ncd,nd->nc",observed,projected)/(.5+np.square(projected).sum(-1,keepdims=True))
    scale=scale.clip(0.,1.)*tr.mask[r]
    path=table.arm[r,:,np.maximum(table.h-1-delay,0),:3]
    change=path[:,len(PROBES):]-path[:,probe,None]
    v=1000.*scale[:,:,None,None]*(movement[:,None,None]+change[:,None])
    v=v.reshape(n,len(TEST),3,len(QUERY),3)
    return np.concatenate([delta(v).reshape(n,len(TEST),3,12),np.linalg.norm(v,axis=-1)],axis=-1)


def fixed(table,ix,scope):
    """Mean of training-task travel per action, weighting episodes equally."""
    p=table.p
    output=np.zeros((len(ix),len(TEST),3,20))
    for task in np.unique(p.task):
        keep=p.split=="train"
        if scope=="other":keep&=p.task!=task
        if scope=="same":keep&=p.task==task
        # The score uses the most displaced movable object in a scene.
        travel=np.linalg.norm(table.y[keep][:,KNOWN],axis=-1).max(-1)
        g=p.group[keep]
        avg=np.mean([travel[g==k].mean((0,1)) for k in np.unique(g)],axis=0)
        output[p.task[ix]==task,:,:,12:]=avg
    return output


def distribution(value,high):
    extreme=(np.max if high else np.min)(value,axis=-1,keepdims=True)
    ties=np.isclose(value,extreme,rtol=0.,atol=1.e-7)
    return ties/ties.sum(-1,keepdims=True)


def choose(value,target):
    """Cost above the best alternative for two separately assigned goals."""
    upper=distribution(value,True)
    lower=distribution(value,False)
    high=(upper*(np.max(target,-1,keepdims=True)-target)).sum(-1)
    low=(lower*(target-np.min(target,-1,keepdims=True))).sum(-1)
    return .5*(high+low),high,low,.5*(upper+lower)


def values(y,mask,pred):
    # y is decision x hidden condition x action x object x coordinate.
    actual=np.moveaxis(y,2,3)
    target=delta(actual)
    diff=pred[...,:12].reshape(target.shape)-target
    per=np.linalg.norm(diff,axis=-1)
    per=(per*mask[:,None,:,None]).sum(2)/mask.sum(-1)[:,None,None]
    distance=np.linalg.norm(y,axis=-1).max(-1)
    decision=np.where(mask[:,None,:,None],pred[...,12:],0.).max(2)
    loss,high,low,probs=choose(decision,distance)
    results=dict(effects=per.mean(-1),spatial=per[:,:,:3].mean(-1),clock=per[:,:,3],
                 regret=loss,move=high,keep=low,travel=np.abs(decision-distance).mean(-1))
    for a,label in enumerate(PAIRS):results["effect_"+label]=per[:,:,a]
    return results,probs


def summarize(p,ix,cost):
    groups=np.unique(p.group[ix])
    task=np.asarray([p.meta[g]["task"] for g in groups])
    scenes=np.asarray([p.meta[g]["scene"] for g in groups])
    by_episode={k:np.array([v[p.group[ix]==g].mean() for g in groups]) for k,v in cost.items()}
    comparisons=list(CONTRASTS)+[("fixed","experience_video"),("fixed","experience"),
        ("unchanged","experience"),("zero","experience"),("prior","proprio"),
        ("prior_video","proprio_video"),("zero","prior"),("zero","prior_video")]
    report={}
    for name in ["all",*np.unique(task)]:
        live=np.ones_like(task,bool) if name=="all" else task==name
        def row(v):
            z=v[live]
            return dict(interval=uncertainty(scenes[live],z),episodes=int(len(z)),
                        positive=int(np.sum(z>0)),negative=int(np.sum(z<0)))
        r={"mean":{k:float(v[live].mean()) for k,v in by_episode.items()}}
        r["gain"]={a+"-to-"+b:row(by_episode[a]-by_episode[b])
                   for a,b in comparisons if a in cost and b in cost}
        if all(k in cost for k in INTERACTION):
            r["interaction"]=row(sum(by_episode[k]*v for k,v in INTERACTION.items()))
        report[name]=r
    return report,by_episode


def score(table,folder,dest):
    cfg,ix,pred=read_fits(table,folder)
    y=table.y[ix][:,TEST]
    hit=table.hits[ix][:,TEST,len(PROBES):]
    flags=table.flags[ix][:,TEST,len(PROBES):]
    template=next(iter(pred.values()))
    pred["zero"]=np.zeros_like(template)
    pred["unchanged"]=transport(table,ix,cfg["probe"])
    pred["fixed"]=fixed(table,ix,cfg["scope"])
    cost={};safety={};selection={}
    for k,model in pred.items():
        data,prob=values(y,table.mask[ix],model)
        selection[k]=prob
        for metric,loss in data.items():cost.setdefault(metric,{})[k]=loss
        safety[k]=dict(hit=float(np.sum(prob*hit)),
                       expected_flags=np.einsum("nwa,nwac->c",prob,flags.astype(float)).tolist())
    travel=np.linalg.norm(y,axis=-1).max(-1)
    spread=np.ptp(travel,axis=-1)
    primary=float(spread.mean())
    results=dict(spec=cfg,flags=flags.sum((0,1,2)).tolist(),
        hit_change=int((hit!=hit[...,:1]).any(-1).sum()),chosen=safety,
        treatments=QUERY,cases=spread.size,travel_spread=primary,
        examples_above_5=int((spread>=DEADBAND).sum()),
        count_larger=[int((np.abs(travel[...,i]-travel[...,i+1])>=DEADBAND).sum()) for i in range(0,len(QUERY),2)],
        code=sha(Path(__file__)),plan=sha(folder/"design.json"))
    pairs=[]
    for metric,c in cost.items():
        results[metric],rows=summarize(table.p,ix,c)
        for j,g in enumerate(np.unique(table.p.group[ix])):
            meta=table.p.meta[g]
            pairs.append([metric,meta["task"],meta["scene"],*[v[j] for v in rows.values()]])
    dest.mkdir(parents=True,exist_ok=False)
    with (dest/"episodes.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["metric","task","scene",*pred])
        w.writerows(pairs)
    (dest/"results.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    np.savez_compressed(dest/"individual.npz",ix=ix,spread=spread,
         **{k+"_"+v:arr for k in ("effects","regret","travel") for v,arr in cost[k].items()},
         **{"choice_"+k:v for k,v in selection.items()})
    print(results["cases"],results["examples_above_5"],results["hit_change"],results["flags"])
    for m in ("effects","spatial","clock","regret"):
        row=results[m]["all"]
        print(m,{k:round(v,4) for k,v in row["mean"].items()},row.get("interaction"),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("fit",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    config=json.loads((args.fit/"design.json").read_text())
    score(prepare(args.root,config["h"]),args.fit,args.out)
