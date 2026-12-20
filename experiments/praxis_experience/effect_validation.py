"""Test task shift, loss sensitivity and effect detection on the same splits.

For each training scope the mean forecast uses the original estimator and
training features. An additional forecast predicts a conditional geometric
median of pairwise action effects. A randomized tree votes with one empirical
training outcome from the reached leaf and one sampled pad setting. The
unknown gain is integrated with piecewise linear weights from prior experience.
This follow-up was designed after looking at the original action effect results.
"""
from __future__ import annotations
from pathlib import Path
import json
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import roc_auc_score,average_precision_score
from local_effects import (protocol,load_data,load_targets,targets,TEST,LO,HI,
    read_colors,sensors,pairs,interpolate,FORESTS,TASKS,LEVELS,SENSITIVITY)
from native_readout import uncertainty
from surface_analysis import sha

SCOPE=("other","same","pooled")
METHOD=("history","video","feedback")


def geometric_median(y,rounds=24,epsilon=1.e-6):
    """Weiszfeld iteration with an epsilon floor for repeated samples."""
    x=np.median(y,axis=0)
    for j in range(rounds):
        error=y-x
        w=1./np.maximum(np.sqrt(np.einsum("...i,...i->...",error,error)),epsilon)
        step=np.einsum("t...i,t...->...i",error,w)/w.sum(0)[...,None]
        x+=step
        if np.abs(step).max()<epsilon:break
    return x


def draw_one(model,x,queries,samples,weights,levels,rng):
    """Draw independent support rows for each reached leaf without future labels."""
    leaves=model.apply(x)
    query=model.apply(queries)
    sort=np.argsort(leaves,kind="stable")
    start=np.searchsorted(leaves[sort],query,side="left")
    end=np.searchsorted(leaves[sort],query,side="right")
    assert (end>start).all()
    # Each training object receives equal weight within an episode.
    cdf=np.r_[0.,np.cumsum(weights[sort])]
    lo=cdf[start]
    u=lo+rng.random(len(lo))*(cdf[end]-lo)
    chosen=sort[np.searchsorted(cdf,u,side="right")-1]
    assert (leaves[chosen]==query).all()
    n=len(levels)
    assert n==len(chosen)
    world=rng.integers(0,3,size=levels.shape)*3+levels
    gathered=samples[chosen[:,None],world]
    return gathered[:,:,HI]-gathered[:,:,LO]


def train_predict(x,labels,outcomes,train,keep,group,ev,gain):
    eligible=train[:,None]&keep
    ids=np.where(eligible)[0]
    w=1./np.bincount(group[ids])[group[ids]]
    weight=w/w.mean()
    truth=labels[eligible]
    source=x[eligible]
    valid=np.where(keep[ev])
    xev=x[ev][valid]
    p=gain[valid[0]]
    # Clamp interpolated gains at the two extremes observed in training.
    mass=np.maximum(0.,1.-np.abs(np.clip(p,.8,1.2)[...,None]-LEVELS)/.2)
    limit=mass.cumsum(-1)
    reps=[]
    draws=[]
    distribution=np.moveaxis(outcomes[:,:9],3,1)[eligible]
    for seed in FORESTS:
        model=ExtraTreesRegressor(n_estimators=80,min_samples_leaf=4,max_features=.65,
                                   random_state=seed,n_jobs=1)
        model.fit(source,truth.reshape(len(truth),-1),sample_weight=weight)
        reps.append(model.predict(xev).reshape(len(xev),*truth.shape[1:]))
        rng=np.random.default_rng([seed,774353])
        for tree in model.estimators_:
            lev=(rng.random(p.shape)[...,None]>limit).sum(-1).clip(max=2)
            draws.append(draw_one(tree,source,xev,distribution,weight,lev,rng).astype("f4"))
    effect=np.mean(reps,0)
    change=pairs(interpolate(effect,p))
    observations=np.stack(draws)
    chance=(np.linalg.norm(observations,axis=-1)>SENSITIVITY).mean(0)
    robust=np.empty_like(change)
    for i in range(0,len(robust),60):
        j=i+60
        robust[i:j]=geometric_median(observations[:,i:j])
    return valid,change,robust,chance


def task(job):
    root,out,h,scope,method=job
    p=load_data(root/"audit")
    frozen=protocol(root,p)
    idx=frozen["index"]
    target,mask,_,_=load_targets(p,root/"local",h)
    labels=targets(target)["effect"]
    real,dream=read_colors(p,root/"colors")
    *_,x=sensors(p,h,real,dream,0)
    shape=len(idx),len(TEST),len(LO),3
    mean=np.zeros((*shape,3))
    median=np.zeros_like(mean)
    prob=np.zeros(shape)
    for t in TASKS:
        select=p.task[idx]==t
        tr=p.split=="train"
        if scope=="other":tr&=p.task!=t
        if scope=="same":tr&=p.task==t
        ev=idx[select]
        assert set(p.seed[tr]).isdisjoint(p.seed[ev])
        valid,change,robust,chance=train_predict(x[method],labels,target,tr,mask,p.group,
                                           ev,frozen["pred"][select])
        rows=np.where(select)[0][valid[0]]
        dest=rows,slice(None),slice(None),valid[1]
        mean[dest]=change
        median[dest]=robust
        prob[dest]=chance
    if scope=="other":
        with np.load(root/"local-score"/f"h{h}"/"predicted.npz",allow_pickle=False) as r:
            original=pairs(interpolate(r[method+"_effect"],frozen["pred"]))
        np.testing.assert_allclose(mean,original*mask[idx,None,None,:,None],atol=1.e-7)
    np.savez_compressed(out/(scope+"_"+method+".npz"),index=idx,mean=mean,median=median,prob=prob)
    print(h,scope,method,flush=True)


def summary(p,idx,vectors,detection,actual,valid,select):
    # Macro-average episodes. Resample matched seed numbers across both tasks.
    groups=np.unique(p.group[idx][select])
    scenes=np.array([p.meta[g]["scene"] for g in groups])
    rows=[p.group[idx]==g for g in groups]
    def mean(val):
        case=(val*valid[:,None,None,:]).sum(-1).mean((1,2))/valid.sum(1)
        return np.array([case[t].mean() for t in rows])
    per={};overall={}
    for name,v in vectors.items():
        d=np.linalg.norm(v-actual,axis=-1)
        per[name]=mean(d)
        overall[name]=dict(mae=float(mean(d).mean()),rmse=float(np.sqrt(mean(d**2).mean())),
            magnitude=float(mean(np.linalg.norm(v,axis=-1)).mean()))
    comparisons={}
    for scope in SCOPE:
        for metric in ("mean","median"):
            for a,b in [("history","zero"),("video","zero"),("video","history"),("feedback","video")]:
                first="_".join([scope,a,metric])
                other="_".join([scope,b,metric]) if b!="zero" else "zero"
                delta=per[first]-per[other]
                comparisons[first+"-"+b]=uncertainty(scenes,delta)
    eligible=np.broadcast_to((valid&select[:,None])[:,None,None],actual.shape[:-1])
    magnitude=np.linalg.norm(actual,axis=-1)
    moved=magnitude>SENSITIVITY
    events=moved[eligible]
    assert events.any() and not events.all()
    classified={}
    for name,values in detection.items():
        score=values[eligible]
        classified[name]=dict(auc=float(roc_auc_score(events,score)),
              ap=float(average_precision_score(events,score)),
              brier=float(mean((moved-values)**2).mean()),response=float(mean(values).mean()))
    return dict(episodes=len(groups),scenes=len(np.unique(scenes)),raw_count=len(events),
                exact_zero=float(mean(magnitude==0.).mean()),close_to_zero=float(mean(magnitude<.001).mean()),
                prevalence=float(events.mean()),macro_events=float(mean(moved).mean()),
                mean_error=overall,comparisons=comparisons,detection=classified)


def score(root,out,h):
    p=load_data(root/"audit")
    idx=protocol(root,p)["index"]
    t,m,_,_=load_targets(p,root/"local",h)
    actual=pairs(t[idx][:,TEST])
    vectors={"zero":np.zeros_like(actual)}
    classify={"zero":np.zeros(actual.shape[:-1])}
    for scope in SCOPE:
        for method in METHOD:
            name=scope+"_"+method
            with np.load(out/(name+".npz"),allow_pickle=False) as f:
                np.testing.assert_array_equal(idx,f["index"])
                for what in ("mean","median"):vectors[name+"_"+what]=f[what]
                classify[name]=f["prob"]
    results={}
    for key in ("all",*TASKS):
        sel=np.ones(len(idx),bool) if key=="all" else p.task[idx]==key
        results[key]=summary(p,idx,vectors,classify,actual,m[idx],sel)
    results.update(h=h,source=sha(__file__),protocol=sha(root/"local-design"/"protocol.json"))
    (out/"results.json").write_text(json.dumps(results,allow_nan=False,indent=2)+"\n")
    print(h,"Finished",flush=True)


if __name__=="__main__":
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("root",type=Path)
    q.add_argument("output",type=Path)
    q.add_argument("--workers",type=int,default=3)
    q.add_argument("--h",type=int,default=12)
    a=q.parse_args()
    out=a.output/f"h{a.h}"
    out.mkdir(exist_ok=True,parents=True)
    work=[(a.root,out,a.h,s,m) for s in SCOPE for m in METHOD if not (out/(s+"_"+m+".npz")).exists()]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:list(pool.map(task,work))
    score(a.root,out,a.h)
