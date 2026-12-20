"""Forecast alternate commands and test motion preservation in restored states."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from effect_protocol import (H,FORESTS,MODES,SENSITIVITY,LEVELS,KNOWN)
from grip_replay import ALPHA,FIT,NOMINAL,UNCHANGED,WORLDS,calibrated
from grip_transfer import TEST,TASKS,prefer_identity
from native_panel import load_data
from native_readout import uncertainty
from image_tracks import read_colors
from online_feedback import sensors
from surface_analysis import sha

LO,HI=np.triu_indices(len(ALPHA),1)
SUPPORT=("raw","constant","physical","supervised","stale","direct","known_gain")
RULES=("zero","history","video","feedback","precalibration","stale_video")


def interpolate(pred,gain):
    """Interpolate the learned outcomes at the gripper gain estimated from support."""
    assert pred.shape[:2]==(len(gain),len(LEVELS)) and np.allclose(LEVELS,[.8,1.,1.2])
    w=np.maximum(0.,1.-np.abs(np.clip(gain,.8,1.2)[...,None]-LEVELS)/.2)
    np.testing.assert_allclose(w.sum(-1),1.,atol=1.e-8)
    return np.einsum("nwq,nq...->nw...",w,pred,optimize=False)


def command_match(raw,gain):
    """Minimize actuator mismatch with known saturation and estimated gain."""
    requested=raw[:,None,None,:]
    q=calibrated(requested,np.asarray(ALPHA)[None,None,:,None],gain[:,:,None,None])
    loss=np.square(q-requested.clip(0.,1.)).mean(-1)
    return prefer_identity(-loss)


def protocol(root,p):
    directory=root/"local-design"
    cfg=json.loads((directory/"protocol.json").read_text())
    for file,expected in cfg["code"].items():
        if sha(Path(__file__).with_name(file))!=expected:
            raise ValueError(f"Source has changed: {file}")
    if sha(directory/"transfer.npz")!=cfg["prior"]:raise ValueError("Transfer plan has changed")
    with np.load(directory/"transfer.npz",allow_pickle=False) as f:
        planned={k:f[k] for k in f.files}
    idx=planned["index"]
    np.testing.assert_array_equal(idx,np.where(p.split=="eval")[0])
    assert np.all(planned["source"]!=p.task[idx])
    return planned


def load_targets(p,folder,h):
    """Join across archives with call, sampler, clock, tape and state checks."""
    n=len(p.group);j=p.index(h)
    target=np.zeros((n,len(WORLDS),len(ALPHA),3,3))
    issues=np.empty((n,len(WORLDS),len(ALPHA),3),bool)
    hit=np.empty((n,len(WORLDS),len(ALPHA)),bool)
    objects=np.zeros((n,3),bool)
    digest=sha(Path(__file__).with_name("local_branches.py"))
    for i,meta in enumerate(p.meta):
        ix=np.where(p.group==i)[0]
        with np.load(folder/(meta["name"]+".npz"),allow_pickle=False) as f:
            aliases=[("call",p["call"][ix]),("sampler",p["seed"][ix]),("tick",p["tick"][ix]),
                  ("source_job",meta["job"]),("split",meta["split"]),("scene",meta["scene"]),
                  ("task",meta["task"]),("code",digest),("horizons",p.horizon),("worlds",WORLDS),
                  ("multipliers",ALPHA),("objects",[o for o in meta["names"] if o!="board"])]
            for key,expected in aliases:np.testing.assert_array_equal(f[key],expected)
            assert f["nominal_bitwise"] and len(set(f["start_sha"]))==len(ix)
            position=f["positions"]
            count=position.shape[-2]
            np.testing.assert_array_equal(position[:,NOMINAL,UNCHANGED],p["objects"][ix,:,:count])
            assert np.isfinite(position).all() and np.isfinite(f["sensor"]).all()
            z=position[:,:,:,j].astype(float)
            effect=1000.*(z-p["object0"][ix,None,None,:count,:])
            if count==1:
                target[ix,:,:,2]=effect[...,0,:]
                objects[ix,2]=True
            else:
                assert count==3
                target[ix]=effect;objects[ix]=True
            issues[ix]=f["flags"]
            hit[ix]=f["success"][:,:,:,j]
    return target,objects,hit,issues


def targets(worlds):
    # Group the 3 x 3 training conditions by gain and average over friction.
    # Order is fixed by grip_replay.FIT. Learning never sees the four
    # intermediate settings or the target task.
    assert worlds.shape[1]==len(WORLDS)
    np.testing.assert_array_equal(np.array(FIT)[:,1].reshape(3,3),np.tile(LEVELS,(3,1)))
    def average(x):
        return x[:,:len(FIT)].reshape(len(x),3,3,*x.shape[2:]).mean(1)
    nominal=worlds[:,NOMINAL,UNCHANGED]
    motion=average(worlds)
    effect=motion-motion.mean(2,keepdims=True)
    cost=average(np.linalg.norm(worlds-nominal[:,None,None],axis=-1))
    # The first dimension after the case indexes RGB objects.
    return {k:np.moveaxis(v,3,1) for k,v in
                [("motion",motion),("effect",effect),("cost",cost)]}


def head(x,y,train,keep,group,ev,seed):
    eligible=train[:,None]&keep
    ids=np.where(eligible)[0]
    w=1./np.bincount(group[ids])[group[ids]]
    truth=y[eligible]
    model=ExtraTreesRegressor(n_estimators=80,min_samples_leaf=4,max_features=.65,
                               random_state=seed,n_jobs=1)
    model.fit(x[eligible],truth.reshape(len(truth),-1),sample_weight=w/w.mean())
    pred=model.predict(x[ev].reshape(len(ev)*3,-1))
    return np.moveaxis(pred.reshape(len(ev),3,*truth.shape[1:]),1,3)


def forecasts(p,x,targets,mask,planned,seed):
    idx=planned["index"]
    pred={}
    for t in TASKS:
        train=(p.split=="train")&(p.task!=t)
        selected=p.task[idx]==t
        ev=idx[selected]
        assert set(p.task[ev]).isdisjoint(p.task[train])
        assert set(p.seed[ev]).isdisjoint(p.seed[train])
        assert np.unique(p.group[train]).size==32 and np.unique(p.group[ev]).size==8
        for method in MODES:
            for key,y in targets.items():
                raw=head(x[method],y,train,mask,p.group,ev,seed)
                name=method+"_"+key
                if name not in pred:
                    pred[name]=np.full((len(idx),*raw.shape[1:]),np.nan)
                pred[name][selected]=raw
    if any(not np.isfinite(v).all() for v in pred.values()):raise ValueError("Invalid forecasts")
    return pred


def object_error(diff,keep):
    """Average over valid objects first, then alternatives."""
    d=np.linalg.norm(diff,axis=-1)
    return (d*keep[:,None,None,:]).sum(-1).mean(-1)/keep.sum(1)[:,None]


def pairs(v):
    return v[:,:,HI]-v[:,:,LO]


def analyze(p,target,mask,hit,issues,pred,plan,h):
    idx=plan["index"]
    valid=mask[idx]
    truth=target[idx][:,TEST]
    realized=pairs(truth)
    intended=target[idx,NOMINAL,UNCHANGED]
    cost=np.linalg.norm(truth-intended[:,None,None],axis=-1).max(-1)
    spread=np.linalg.norm(realized,axis=-1).max((-2,-1))
    responsive=spread>SENSITIVITY
    raw=plan["raw"]
    commands=p["commands"][idx,:h,-1]
    select={k:plan[k] for k in SUPPORT}
    gain=plan["pred"]
    select["gain_command"]=command_match(commands,gain)
    select["exact_command"]=command_match(commands,np.broadcast_to(KNOWN[TEST],gain.shape))
    select["oracle"]=prefer_identity(-cost)
    rows={"zero_forecast":object_error(truth,valid),"zero_effects":object_error(realized,valid)}
    for arm in RULES[1:]:
        supplied=gain
        base=arm
        if arm=="precalibration":
            supplied=np.ones_like(gain);base="video"
        if arm=="stale_video":
            supplied=gain[:,[1,0,3,2]];base="video"
        f=interpolate(pred[base+"_motion"],supplied)
        centered=interpolate(pred[base+"_effect"],supplied)
        rows[arm+"_forecast"]=object_error(f-truth,valid)
        rows[arm+"_effects"]=object_error(pairs(centered)-realized,valid)
        rows[arm+"_implicit"]=object_error(pairs(f)-realized,valid)
        predicted_cost=interpolate(pred[base+"_cost"],supplied)*valid[:,None,None]
        select[arm]=prefer_identity(-predicted_cost.max(-1))
    at=np.arange(len(idx))[:,None],np.arange(len(TEST))[None,:]
    baseline=cost[(*at,raw)]
    best=cost.min(-1)
    new_hits=hit[idx][:,TEST]
    for k,choice in select.items():
        c=cost[(*at,choice)]
        rows[k+"_preserve"]=c
        rows[k+"_regret"]=c-best
        rows[k+"_fraction_better"]=(c<baseline-1.e-6).astype(float)
        rows[k+"_fraction_worse"]=(c>baseline+1.e-6).astype(float)
        rows[k+"_hit"]=new_hits[(*at,choice)].astype(float)
    assert np.array_equal(cost[(*at,select["oracle"])],best)
    stats=dict(trials=int(np.prod(target.shape[:3])),horizon=h,calls=len(idx),
           regimes=len(TEST),candidates=len(ALPHA),episodes=int(np.unique(p.group[idx]).size),
           transfer_trials=int(cost.size),pairs=len(HI),responsive=int(responsive.sum()),
           calls_affected=int(responsive.any(-1).sum()),nominal_exact=True,
           issue_counts=issues.sum((0,1,2)).tolist(),
           distinct_hit_outcomes=int((new_hits.any(-1)!=new_hits.all(-1)).sum()))
    comparison=[(a+"_"+m,b+"_"+m) for m in ("effects","forecast")
                  for a,b in [("video","history"),("feedback","video"),("video","zero"),
              ("video","precalibration"),("video","stale_video"),("history","zero")]]
    comparison.extend([(a+"_preserve",b+"_preserve") for a,b in [
             ("video","history"),("video","raw"),("feedback","video"),("video","gain_command"),
             ("gain_command","raw"),("physical","raw"),("supervised","raw"),("supervised","constant"),
             ("supervised","stale"),("oracle","raw"),("video","precalibration"),("video","stale_video")]])
    result={}
    for label,use in [("all",np.ones_like(responsive)),("responsive",responsive)]:
        result[label]={}
        for name in ["all",*TASKS]:
            use_cases=np.ones(len(idx),bool) if name=="all" else p.task[idx]==name
            here=use&use_cases[:,None]
            groups=np.unique(p.group[idx][here.any(1)])
            if not len(groups):continue
            scene=np.array([p.meta[g]["scene"] for g in groups])
            group_masks=[here&(p.group[idx]==g)[:,None] for g in groups]
            per={k:np.array([v[z].mean() for z in group_masks]) for k,v in rows.items()}
            score={k:float(v.mean()) for k,v in per.items()}
            contrasts={}
            for a,b in comparison:
                z=per[a]-per[b]
                contrasts[a+"-"+b]=dict(delta=uncertainty(scene,z),wins=int((z<0.).sum()),
                      losses=int((z>0.).sum()))
            result[label][name]=dict(episodes=len(groups),scene_ids=int(np.unique(scene).size),
                trials=int(here.sum()),performance=score,contrasts=contrasts,
                changed_hits=int((here&(new_hits.any(-1)!=new_hits.all(-1))).sum()))
    array=dict(index=idx,scene=p.seed[idx],task=p.task[idx],group=p.group[idx],cost=cost,
            responsive=responsive,spread=spread,success=new_hits,methods=list(select),
            selected=np.stack(list(select.values()),-1),**rows)
    return dict(stats=stats,sections=result),array


def run(job):
    root,out,h=job
    folder=out/f"h{h}"
    folder.mkdir(exist_ok=True,parents=True)
    p=load_data(root/"audit")
    planned=protocol(root,p)
    target,mask,hit,issues=load_targets(p,root/"local",h)
    labels=targets(target)
    y,d=read_colors(p,root/"colors")
    *_,x=sensors(p,h,y,d,0)
    predictors=[]
    for seed in FORESTS:
        predictors.append(forecasts(p,x,labels,mask,planned,seed))
    pred={k:np.mean([r[k] for r in predictors],axis=0) for k in predictors[0]}
    np.savez_compressed(folder/"predicted.npz",index=planned["index"],**pred)
    report,examples=analyze(p,target,mask,hit,issues,pred,planned,h)
    np.savez_compressed(folder/"scores.npz",**examples)
    report.update(protocol=sha(root/"local-design"/"protocol.json"),scoring=sha(__file__))
    (folder/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(h,report["stats"],flush=True)
    return h


if __name__=="__main__":
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("root",type=Path)
    q.add_argument("out",type=Path)
    q.add_argument("--workers",type=int,default=2)
    q.add_argument("--horizons",nargs="+",type=int,default=[H,3,6,18])
    a=q.parse_args()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(run,[(a.root,a.out,h) for h in a.horizons]))
