"""Test whether seeing one response improves the choice between two untried grips."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from probe_data import (prepare,features,PROBES,DEFAULT,CHANNELS,H,TRAIN,TEST,
        TASKS,SEED,STUDIES,DEADBAND)
from surface_analysis import sha
from native_readout import uncertainty

PAIRS=[("history","before"),("video","before_video"),("video","history"),("error","video"),
       ("video","strong"),("history","strong"),("video","shuffled"),("history","proprio"),
       ("privileged","history"),("history","fixed")]
ALL=[("before",None,"history"),("before_video",None,"video")]+[(c,DEFAULT,c) for c in CHANNELS]
ALL+=[(c+str(j),j,c) for c in ("history","video") for j in PROBES if j!=DEFAULT]


def regret(pred,truth):
    """Regret for choosing the larger and smaller motion on separate resets."""
    return .5*(np.abs(truth)-np.sign(pred)*truth)


def indices(keep,worlds):
    return np.repeat(np.where(keep)[0],len(worlds)),np.tile(worlds,int(keep.sum()))


def train_one(t,tr,ev,probe,channel,tree_seed,trees=96):
    rows,world=indices(tr,TRAIN)
    z=t.target[rows,world]
    if probe is None:
        # No interaction means the model can only estimate the prior.
        z=z.reshape(-1,len(TRAIN)).mean(1)
        rows=rows[::len(TRAIN)];world=world[::len(TRAIN)]
    X=features(t,rows,world,probe,channel)
    label=t.p.group[rows]
    w=1./np.bincount(label)[label]
    n=4 if probe is None else 12
    model=ExtraTreesRegressor(n_estimators=trees,min_samples_leaf=n,max_features=.5,
                              random_state=tree_seed,n_jobs=1)
    model.fit(X,z,sample_weight=w/w.mean())
    return model.predict(features(t,*ev,probe,channel))


def groups(p,t,scope):
    tr=p.split=="train"
    ev=(p.split=="eval")&(p.task==t)
    if scope=="other":tr&=p.task!=t
    if scope=="same":tr&=p.task==t
    assert not set(p.seed[tr])&set(p.seed[ev])
    assert np.unique(p.group[tr]).size==(64 if scope=="pooled" else 32)
    return tr,ev


def predictions(t,scope):
    p=t.p
    hold=p.split=="eval"
    idx=np.where(hold)[0]
    out={k:np.full((len(idx),len(TEST)),np.nan) for k,_,_ in ALL}
    out["fixed"]=np.zeros_like(out["before"])
    out["strong"]=np.ones_like(out["before"])
    out["tie"]=np.zeros_like(out["before"])
    for task in TASKS:
        tr,ev=groups(p,task,scope)
        use=ev[hold]
        sources=np.unique(p.group[tr])
        x=t.target[:,TRAIN].mean(1)
        out["fixed"][use]=np.mean([x[p.group==g].mean() for g in sources])
        for k,probe,channel in ALL:
            z=train_one(t,tr,indices(ev,TEST),probe,channel,SEED)
            out[k][use]=z.reshape(-1,len(TEST))
        print("Trained",t.h,scope,task,flush=True)
    for k,z in out.items():
        assert np.isfinite(z).all(),k
        if k in ("before","before_video"):
            np.testing.assert_allclose(np.ptp(z,axis=1),0.)
    # Matched state, probe and pad friction with the opposite response gain.
    out["shuffled"]=out["video"][:,[1,0,3,2]]
    return idx,out


def summarize(p,idx,true,pred):
    records={}
    scores={k:dict(regret=regret(v,true),forecast_error=np.abs(v-true),
           correct=(np.sign(v)==np.sign(true)).astype(float)+.5*(v==0.)*(true!=0.))
              for k,v in pred.items()}
    for key,mask in (("all",np.ones_like(true,bool)),("at_least_5mm",np.abs(true)>=DEADBAND)):
        records[key]={}
        for task in ("all",*TASKS):
            keep=mask.copy()
            if task!="all":keep[p.task[idx]!=task]=False
            group=p.group[idx]
            group_ids=np.unique(group[keep.any(-1)])
            if not len(group_ids):continue
            seeds=np.array([p.meta[g]["scene"] for g in group_ids])
            def mean(v):
                return np.array([v[keep&(group==g)[:,None]].mean() for g in group_ids])
            perf={k:{a:mean(v) for a,v in d.items() if a!="correct" or key!="all"}
                  for k,d in scores.items()}
            avg={k:{f:float(v.mean()) for f,v in d.items()} for k,d in perf.items()}
            changes={a+"-"+b:{m:uncertainty(seeds,v-perf[b][m]) for m,v in perf[a].items()}
                                 for a,b in PAIRS}
            records[key][task]=dict(episodes=len(group_ids),seeds=len(np.unique(seeds)),cases=int(keep.sum()),
                   mean_gap=float(mean(np.abs(true)).mean()),positive_5mm=int((true[keep]>=DEADBAND).sum()),
                   negative_5mm=int((true[keep]<=-DEADBAND).sum()),performance=avg,contrasts=changes)
    return records


def run(job):
    root,folder,h,scope=job
    out=folder/f"h{h}"/scope
    out.mkdir(parents=True,exist_ok=True)
    cfg=root/"probe-plan"/"protocol.json"
    assert json.loads(cfg.read_text())["source"]==sha(Path(__file__).with_name("probe_data.py"))
    t=prepare(root,h)
    idx,forecasts=predictions(t,scope)
    pred=out/"predictions.npz"
    np.savez_compressed(pred,index=idx,**forecasts)
    digest=sha(pred)
    # Only this scoring pass reads the unseen worlds' query displacements.
    truth=t.target[idx][:,TEST]
    scores=summarize(t.p,idx,truth,forecasts)
    scores.update(h=h,scope=scope,protocol=sha(cfg),predictions=digest,source=sha(__file__))
    (out/"results.json").write_text(json.dumps(scores,allow_nan=False,indent=2)+"\n")
    r=scores["all"]["all"]
    print("Finished",h,scope,r["positive_5mm"],r["negative_5mm"],
          {k:round(v["regret"],3) for k,v in r["performance"].items()},flush=True)


if __name__=="__main__":
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("root",type=Path)
    q.add_argument("folder",type=Path)
    q.add_argument("--workers",type=int,default=3)
    q.add_argument("--horizons",type=int,nargs="+",default=[H,3,6,18])
    a=q.parse_args()
    jobs=[(a.root,a.folder,h,s) for h in a.horizons for s in STUDIES]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(run,jobs))
