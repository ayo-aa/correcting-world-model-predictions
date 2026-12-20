"""Predict when compensating for a response change helps preserve motion.

All decisions compare the original control with the gain-calibrated control.
The calibrated alternative is identical to the one in effect_choice.py.
Fit three measures of the improvement per action from source counterfactuals. Only the
profitable sign of the predicted reduction triggers an intervention. All
inference features, including the experience estimate, precede execution.
The evaluation reuses previous held-out scenes and is exploratory.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from local_effects import (load_data,load_targets,protocol,command_match,TASKS,
        NOMINAL,UNCHANGED,FIT,LEVELS,read_colors,sensors,FORESTS,interpolate)
from effect_validation import SCOPE,METHOD
from native_readout import uncertainty
from surface_analysis import sha


def prior_targets(outcomes):
    """Average benefit over friction at each available response gain."""
    goal=outcomes[:,NOMINAL,UNCHANGED]
    training=outcomes[:,:len(FIT)]
    cost=np.linalg.norm(training-goal[:,None,None],axis=-1).max(-1)
    delta=cost[:,:,UNCHANGED,None]-cost
    assert len(FIT)==3*len(LEVELS)
    assert np.all(delta[:,:,UNCHANGED]==0.)
    # Equal influence for the three pad friction settings. Include the cost
    # contrast itself, utility direction, and paired harm/recovery counts.
    def avg(x):
        return x.reshape(len(x),3,len(LEVELS),-1).mean(1)
    return {"mm":avg(delta),"wins":avg(np.sign(np.where(np.abs(delta)>.001,delta,0.))),
            "over5":avg((cost[:,:,UNCHANGED,None]>5.).astype(float)-(cost>5.))}


def reduce_objects(values,valid):
    """Pool object features with a permutation-invariant mean and range."""
    # The inputs have identical column meanings for all three methods.
    z=np.where(valid[...,None],values,0.)
    m=z.sum(1)/valid.sum(1)[:,None]
    hi=np.where(valid[...,None],values,-np.inf).max(1)
    lo=np.where(valid[...,None],values,np.inf).min(1)
    return np.column_stack([m,hi,lo])


def features(p,mask,h,x):
    # Hand state, tool distance and total gripper reversal all precede motion.
    u=p["commands"][:,:h,-1].astype(float)
    t=p["commands"][:,:h,:3].astype(float)
    motion=np.linalg.norm(t[:,[0,-1]]-p["hand0"][:,None,:3],axis=-1)
    absolute=np.abs(np.diff(t,axis=1)).sum(1)
    v=np.column_stack((p["hand0"],u,np.abs(np.diff(u,axis=1)).sum(1),
        t[:,0],t[:,-1],t[:,-1]-t[:,0],absolute,motion))
    return {k:np.column_stack((v,reduce_objects(x[k],mask))) for k in METHOD}


def train_predict(p,x,y,ids,scope):
    output=np.zeros((len(ids),*y.shape[1:]))
    for name in TASKS:
        ev=p.task[ids]==name
        tr=p.split=="train"
        if scope=="same":tr&=p.task==name
        if scope=="other":tr&=p.task!=name
        assert not set(p.seed[ids[ev]])&set(p.seed[tr])
        tr_group=p.group[tr]
        w=1./np.bincount(tr_group)[tr_group]
        for seed in FORESTS:
            forest=ExtraTreesRegressor(n_estimators=96,min_samples_leaf=4,max_features=.6,
                                         random_state=seed,n_jobs=1)
            forest.fit(x[tr],y[tr].reshape(tr.sum(),-1),sample_weight=w/w.mean())
            pred=forest.predict(x[ids[ev]])
            output[ev]+=pred.reshape(ev.sum(),*y.shape[1:])/len(FORESTS)
    return output


def predict(root,p,target,mask,plan,h):
    idx=plan["index"]
    estimate=plan["pred"]
    raw=p["commands"][idx,:h,-1]
    selected=command_match(raw,estimate)
    source=prior_targets(target)
    real,dream=read_colors(p,root/"colors")
    *_,inputs=sensors(p,h,real,dream,0)
    feats=features(p,mask,h,inputs)
    predicted={}
    for scope in SCOPE:
        for name,values in feats.items():
            for target_name,targets in source.items():
                forecast=train_predict(p,values,targets,idx,scope)
                score=interpolate(forecast,estimate)
                use=np.take_along_axis(score,selected[...,None],axis=-1)[...,0]
                predicted[scope+"_"+name+"_"+target_name]=use
    return selected,predicted


def evaluate(p,plan,calibrate,pred,cost):
    pos=plan["index"]
    group=p.group[pos]
    all_group=np.unique(group)
    seed=np.array([p.meta[g]["scene"] for g in all_group])
    task=np.array([p.meta[g]["task"] for g in all_group])
    reference=cost[:,:,UNCHANGED]
    alternative=np.take_along_axis(cost,calibrate[...,None],axis=-1)[...,0]
    true_change=reference-alternative
    candidates={"raw":np.zeros_like(true_change,bool),"direct":calibrate!=UNCHANGED,
                "oracle":true_change>0.}
    candidates.update({k:(v>0.)&(calibrate!=UNCHANGED) for k,v in pred.items()})
    def macro(vals):
        return np.array([vals[group==g].mean() for g in all_group])
    report={}
    scores={}
    for name,apply in candidates.items():
        result=np.where(apply,alternative,reference)
        scores[name]=result
        stats=dict(count=int(apply.sum()),error=float(macro(result).mean()),
                 helped=int((result<reference-.001).sum()),hurt=int((result>reference+.001).sum()),
                 over5=int((result>5.).sum()),over20=int((result>20.).sum()),
                 vs_raw=uncertainty(seed,macro(result-reference)),
                 vs_direct=uncertainty(seed,macro(result-alternative)))
        stats["by_task"]={t:float(macro(result)[task==t].mean()) for t in TASKS}
        report[name]=stats
    comparisons={}
    for scope in SCOPE:
        for metric in ("mm","wins","over5"):
            keys=[scope+"_"+k+"_"+metric for k in METHOD]
            for j in (1,2):
                comparisons[keys[j]]=uncertainty(seed,macro(scores[keys[j]]-scores[keys[j-1]]))
    return dict(cases=int(reference.size),report=report,comparisons=comparisons)


def run(job):
    root,out,h=job
    out=out/f"h{h}"
    out.mkdir(exist_ok=True,parents=True)
    p=load_data(root/"audit")
    plan=protocol(root,p)
    target,mask,_,_=load_targets(p,root/"local",h)
    chosen,pred=predict(root,p,target,mask,plan,h)
    np.savez_compressed(out/"predictions.npz",choice=chosen,index=plan["index"],**pred)
    with np.load(root/"local-score"/f"h{h}"/"scores.npz") as f:
        np.testing.assert_array_equal(plan["index"],f["index"])
        np.testing.assert_array_equal(chosen,f["selected"][:,:,list(f["methods"]).index("gain_command")])
        metrics=evaluate(p,plan,chosen,pred,f["cost"])
    metrics.update(h=h,source=sha(__file__))
    (out/"results.json").write_text(json.dumps(metrics,indent=2,allow_nan=False)+"\n")
    print(h,*[round(metrics["report"][k]["error"],4) for k in
                  ("direct","other_history_mm","other_video_mm","same_video_mm","pooled_video_mm")],flush=True)


if __name__=="__main__":
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("root",type=Path)
    q.add_argument("out",type=Path)
    q.add_argument("--workers",type=int,default=3)
    a=q.parse_args()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(run,[(a.root,a.out,h) for h in (12,3,6,18)]))
