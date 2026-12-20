"""Re-estimate the value of imagined motion with task and scene exclusions.

Each observation receives an out-of-fold prediction. The cross-task variant
trains only on the other task and excludes the test seed from both tasks.
No simulator coordinates enter the fitting targets. Only the scoring pass
uses those privileged labels. The original 16 evaluation episodes figure in
this larger, exploratory reanalysis and are not independent replication data.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.ensemble import ExtraTreesRegressor

from color_evidence import TRACK_TIMES
from native_panel import load_data
from native_readout import lag, digest, uncertainty
from image_tracks import read_colors, between, labels
from online_feedback import sensors, loss

REPEATS=[312106,60642,931771]
CONDITIONS=["mixed","other"]
PAIRS=[("video","history"),("history","bare"),("feedback","video"),
       ("video","swapped"),("feedback","raw_past"),("history","cmd"),
       ("video","cmd"),("bare_video","bare"),("feedback","history")]
NAMES=["cmd","bare","bare_video","history","video","feedback","raw_past","swapped"]


def folds(p):
    seeds=np.unique(p.seed[p.split!="pilot"])
    assert len(seeds)==40
    order=np.random.default_rng(39014).permutation(seeds)
    allfolds=np.full(len(p.seed),-1,int)
    for i,part in enumerate(np.split(order,5)):
        ix=np.isin(p.seed,part)
        assert np.unique(p.group[ix]).size==16
        allfolds[ix]=i
    return allfolds


def data(p,obs,dream,h,threshold):
    base,y,pre,can,mask,phi,x=sensors(p,h,obs,dream,threshold)
    # A control uses the initial visible object, measured earlier motion and
    # hand state, without the image-plane tool proximity calculation.
    t=TRACK_TIMES.index(h)
    s=obs[:,0,threshold,0]
    prev=lag(p,between(s,obs[:,t,threshold,0]))
    q=p["commands"][:,:h]
    raw=np.column_stack([p["hand0"],q[:,h-1,:3]-p["hand0"][:,:3],q[:,-1,3:],
                         q[:,:,-1].min(1),q[:,:,-1].max(1),q[:,:,-1].mean(1),
                         np.abs(np.diff(q[:,:,:3],axis=1)).sum(1),p["tick"]])
    broadcast=np.broadcast_to(raw[:,None,:],s.shape[:2]+(raw.shape[1],))
    x["bare"]=np.concatenate([broadcast,s[...,:6],prev],axis=-1)
    forecast=x["video"][...,-5:]
    x["bare_video"]=np.concatenate([x["bare"],forecast],axis=-1)
    x["raw_past"]=np.concatenate([x["video"],lag(p,base)],axis=-1)
    assert x["raw_past"].shape==x["feedback"].shape
    assert set(x)==set(NAMES)-{"swapped"}
    return x,y,can,mask


def matches(p,tr,ev):
    """For each test command find a similar command from another test scene.

    Keep task and call index fixed whenever possible. Use only information
    available at the forecast time. No observed outcome enters the match.
    """
    cmd=p["commands"]
    z=np.column_stack([p["hand0"],cmd[:,[2,5,11,17],:3].reshape(len(cmd),-1),
                       cmd[:,[2,5,11,17],-1]])
    scale=z[tr].std(0).clip(.015)
    d=cdist(z[ev]/scale,z[ev]/scale)
    different=p.group[ev,None]!=p.group[ev][None,:]
    same=p.task[ev,None]==p.task[ev][None,:]
    d[~(different&same)]=np.inf
    d+=10*np.abs(p["call"][ev,None]-p["call"][ev][None,:])
    assert np.isfinite(d.min(1)).all()
    pairs=ev[d.argmin(1)]
    assert np.all(p.seed[pairs]!=p.seed[ev]) and np.all(p.task[pairs]==p.task[ev])
    return pairs


def learner(x,y,visible,train,ev,group,seed,extra=None):
    keep=visible&train[:,None]
    ids=np.where(keep)[0]
    w=1/np.bincount(group[ids])[group[ids]]
    m=ExtraTreesRegressor(n_estimators=112,min_samples_leaf=4,max_features=.65,
                          random_state=seed,n_jobs=1)
    m.fit(x[keep],y[keep],sample_weight=w/w.mean())
    stack=x[ev] if extra is None else np.concatenate([x[ev],extra])
    pred=m.predict(stack.reshape(-1,stack.shape[-1])).reshape(len(stack),3,2)
    return pred[:len(ev)],pred[len(ev):]


def run_one(job):
    root,out,h,threshold,random_seed=job
    p=load_data(root/"audit")
    real,pred=read_colors(p,root/"colors")
    idx=folds(p)
    x,y,visible,mask=data(p,real,pred,h,threshold)
    result={}
    for evaluation in CONDITIONS:
        predictions={name:np.full_like(y,np.nan) for name in NAMES}
        supplied=np.full(len(idx),-1)
        for fold in range(5):
            for task in (np.unique(p.task) if evaluation=="other" else ["all"]):
                use=(idx>=0)&(idx!=fold)
                hold=idx==fold
                if evaluation=="other":
                    use&=p.task!=task
                    hold&=p.task==task
                    assert set(p.task[use]).isdisjoint(p.task[hold])
                assert set(p.seed[use]).isdisjoint(p.seed[hold])
                ev=np.flatnonzero(hold)
                swap=matches(p,use,ev)
                supplied[ev]=swap
                artificial=x["video"][ev].copy()
                artificial[:,:,-5:]=x["video"][swap,:,-5:]
                for method,features in x.items():
                    main,negative=learner(features,y,visible,use,ev,p.group,random_seed,
                        artificial if method=="video" else None)
                    predictions[method][ev]=main
                    if method=="video":predictions["swapped"][ev]=negative
            print(h,threshold,random_seed,evaluation,fold,flush=True)
        for name,values in predictions.items():
            z=values[idx>=0]
            assert np.isfinite(z).all()
            result[evaluation+"_"+name]=z
        result[evaluation+"_donor"]=supplied[idx>=0]
    file=out/f"rep-{random_seed}.npz"
    with file.with_suffix(".partial").open("wb") as f:
        np.savez_compressed(f,index=np.flatnonzero(idx>=0),fold=idx[idx>=0],**result)
    file.with_suffix(".partial").replace(file)
    return random_seed


def score(root,out,h,threshold):
    p=load_data(root/"audit")
    idx=folds(p)
    ev=np.flatnonzero(idx>=0)
    group=p.group[ev]
    groups=np.unique(group)
    task=np.array([p.meta[g]["task"] for g in groups])
    scene=np.array([p.meta[g]["scene"] for g in groups])
    mask,_,true=labels(p,h)
    d=np.linalg.norm(true[ev],axis=-1)
    strata={"all":mask[ev],"moving":mask[ev]&(d>3.),"small":mask[ev]&(d<=3.)}
    reps=[]
    for seed in REPEATS:
        with np.load(out/f"rep-{seed}.npz") as f:
            np.testing.assert_array_equal(f["index"],ev)
            np.testing.assert_array_equal(f["fold"],idx[ev])
            reps.append({k:f[k] for k in f.files if k.split("_",1)[0] in CONDITIONS})
    rows=[]
    report={}
    mean_predictions={}
    for evaluation in CONDITIONS:
        report[evaluation]={}
        predictions={k:np.mean([r[evaluation+"_"+k] for r in reps],axis=0) for k in NAMES}
        mean_predictions.update({evaluation+"_"+k:z for k,z in predictions.items()})
        for segment,valid in strata.items():
            has=valid.any(-1)
            def average(values):
                ids=[(group==g)&has for g in groups]
                return np.array([values[v].mean() if v.any() else np.nan for v in ids])
            values={k:average(loss(y,true[ev],valid)) for k,y in predictions.items()}
            good=np.isfinite(values[NAMES[0]])
            result={}
            for t in ["all",*np.unique(task)]:
                use=good.copy()
                if t!="all":use&=task==t
                perf={k:float(z[use].mean()) for k,z in values.items()}
                paired={}
                for a,b in PAIRS:
                    e=values[a][use]-values[b][use]
                    paired[a+"-"+b]=dict(delta=uncertainty(scene[use],e),wins=int((e<0).sum()),
                                           losses=int((e>0).sum()))
                result[t]=dict(count=int(use.sum()),performance=perf,paired=paired)
            report[evaluation][segment]=result
            for j,g in enumerate(groups):
                if good[j]:
                    rows.append([evaluation,segment,task[j],scene[j],int(((group==g)&has).sum()),
                             *[values[k][j] for k in NAMES]])
    with (out/"episode.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["train","segment","task","scene","n",*NAMES]);w.writerows(rows)
    (out/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    np.savez_compressed(out/"means.npz",index=ev,fold=idx[ev],mask=mask[ev],truth=true[ev],**mean_predictions)
    for c in CONDITIONS:
        r=report[c]["all"]["all"]
        print(c,r["performance"],r["paired"]["video-history"],flush=True)


def main():
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("root",type=Path)
    q.add_argument("output",type=Path)
    q.add_argument("--horizon",type=int,default=12)
    q.add_argument("--profile",type=int,default=0)
    q.add_argument("--workers",type=int,default=3)
    a=q.parse_args()
    a.output.mkdir(exist_ok=True,parents=True)
    code={f:digest(Path(__file__).with_name(f)) for f in
          ["cross_task_readout.py","online_feedback.py","image_tracks.py","native_readout.py","native_panel.py"]}
    cfg=dict(code=code,h=a.horizon,profile=a.profile,random_seeds=REPEATS,
             primary_pair=PAIRS[0],scene_folds=5,excluded="pilot",primary_segment="all")
    specification=a.output/"protocol.json"
    if specification.exists():
        if json.loads(specification.read_text())!=json.loads(json.dumps(cfg)):
            raise ValueError("Change in specification")
    else:
        specification.write_text(json.dumps(cfg,indent=2,allow_nan=False)+"\n")
    jobs=[(a.root,a.output,a.horizon,a.profile,s) for s in REPEATS if not (a.output/f"rep-{s}.npz").exists()]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(run_one,jobs))
    score(a.root,a.output,a.horizon,a.profile)


if __name__=="__main__":
    main()
