"""Sensitivity checks on direct control and the full 20-movement library.

Exploratory comparison added after examining the original test results. All
future target responses remain confined to training, simulation and scoring.
The predictor receives the same two calibration trajectories for every method.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np

from continuous_physics import CALIBRATION, LAYOUTS, WORLDS, conditions, environment, physics, publish
from continuous_plan import support, model, inputs, load_panel, Q0, QUERY, decisions, sha
from continuous_score import bootstrap, score_hold, novel, RADIUS_MM

ALL=np.array(CALIBRATION+QUERY)


def full_plan(pred,goals,interpolate):
    """Optimize over all 20 known movements, including the calibration actions."""
    if interpolate:
        left=[];right=[]
        for d in np.unique(ALL[:,1]):
            i=np.flatnonzero(ALL[:,1]==d)
            i=i[np.argsort(ALL[i,0])]
            left.extend(i[:-1]);right.extend(i[1:])
        a,b=map(np.array,(left,right))
    else:
        a=b=np.arange(len(ALL))
    v=pred[:,None,b]-pred[:,None,a]
    u=goals[:,:,None]-pred[:,None,a]
    t=((u*v).sum(-1)/np.maximum((v*v).sum(-1),1.e-12)).clip(0,1)
    endpoints=pred[:,None,a]+t[...,None]*v
    moves=ALL[a]+t[...,None]*(ALL[b]-ALL[a])
    best=np.linalg.norm(goals[:,:,None]-endpoints,axis=-1).argmin(-1)
    return moves[np.arange(len(goals))[:,None],np.arange(goals.shape[1]),best]


def distilled(train,test,p,targets,mode="trajectory",full=False):
    """Match the first direct learner with a complete observation feature set."""
    from sklearn.ensemble import ExtraTreesClassifier
    rng=np.random.default_rng(313855)
    g=np.zeros((len(train.seed),16,2))
    g[:,:,0]=rng.uniform(77.,124.,size=g.shape[:2])
    if full:
        labels=full_plan(train.endpoint,g,True)
    else:
        labels=decisions(train.endpoint[:,Q0:],g,True)[0]
    a=labels.reshape(-1,2)
    def x(panel,goals):
        return np.column_stack([np.repeat(inputs(panel,p,mode),goals.shape[1],axis=0),
                                goals[:,:,0].reshape(-1)])
    features=x(train,g)
    z=x(test,targets)
    cls=ExtraTreesClassifier(n_estimators=64,max_features=.85,min_samples_leaf=3,
                              random_state=445,n_jobs=1).fit(features,a[:,1])
    d=cls.predict(z)
    stroke=np.empty_like(d)
    for duration in np.unique(d):
        k=a[:,1]==duration
        stroke[d==duration]=model(90+duration,leaf=2,trees=64).fit(
                  features[k],a[k,0]).predict(z[d==duration])
    return np.column_stack([stroke,d]).reshape(len(test.seed),-1,2)


def candidates(root,folder):
    train=load_panel(root/"surf-fit","fit")
    data=root/"continuous"
    test=support(data)
    cfg=json.loads((data/"plan.json").read_text())
    p=cfg["fixed"]
    with np.load(data/"decisions.npz") as d:
        goals=d["goals"]
        reference=d["actions"][:,d["methods"].tolist().index("direct_free")]
    assert sha(data/"decisions.npz")==cfg["decision_sha"]
    np.testing.assert_allclose(distilled(train,test,p,goals,"distance"),reference,rtol=0,atol=1.e-9)
    controls={"direct_trajectory":distilled(train,test,p,goals),
              "direct_full20":distilled(train,test,p,goals,full=True)}
    with np.load(data/"forecasts.npz") as bank:
        predicted=bank["fixed"]
    # Preserve the first 13 forecasts exactly. Add forecasts for five other
    # probes. Use the two available observed endpoints for their own commands.
    other=np.array([i for i in range(Q0) if i not in (0,p)])
    x=inputs(train,p)
    z=inputs(test,p)
    y=train.endpoint[:,other].reshape(len(x),-1)
    extra=model(p).fit(x,y).predict(z).reshape(len(z),-1,2)
    known=np.empty((len(z),Q0,2))
    known[:,other]=extra
    known[:,[0,p]]=test.endpoint[:,[0,p]]
    full=np.concatenate([known,predicted],axis=1)
    controls["grid20"]=full_plan(full,goals,False)
    controls["free20"]=full_plan(full,goals,True)
    folder.mkdir(exist_ok=False,parents=True)
    out=folder/"actions.npz"
    publish(out,layout=test.seed,methods=list(controls),actions=np.stack(list(controls.values()),axis=1),
            reference_sha=cfg["decision_sha"],code=sha(__file__),fixed=p)
    (folder/"actions.sha256").write_text(sha(out)+"\n")
    print("Frozen",sha(out),flush=True)


def experiment(job):
    seed,data,folder=job
    file=folder/"actions.npz"
    with np.load(file) as c:
        rows=c["layout"]==seed
        acts=c["actions"][rows]
    outputs=np.empty((*acts.shape[:-1],3))
    fails=np.empty((*acts.shape[:-1],5),bool)
    with np.load(data/"physics"/f"{seed}.npz") as f:
        start=str(f["start_sha"])
        np.testing.assert_array_equal(f["worlds"],conditions(seed))
    env=environment(seed)
    total=0
    try:
        for w,condition in enumerate(conditions(seed)):
            cache={}
            for j,moves in enumerate(acts[w]):
                for g,action in enumerate(moves):
                    k=tuple(action)
                    if k not in cache:
                        state,_,_,final,flags,_=physics(env,k,condition)
                        assert state==start
                        cache[k]=final,flags
                    outputs[w,j,g],fails[w,j,g]=cache[k]
            total+=len(cache)
    finally:
        env.close()
    publish(folder/f"{seed}.npz",outcomes=outputs,flags=fails,trials=total,action_sha=sha(file))
    return seed,total


def run(root,folder,nwork):
    assert sha(folder/"actions.npz")== (folder/"actions.sha256").read_text().strip()
    jobs=[(s,root/"continuous",folder) for s in LAYOUTS if not (folder/f"{s}.npz").exists()]
    with ProcessPoolExecutor(max_workers=nwork) as pool:
        for i,(s,n) in enumerate(pool.map(experiment,jobs)):
            print(i+1,s,n,flush=True)


def report(root,folder):
    data=root/"continuous"
    digest=sha(folder/"actions.npz")
    with np.load(folder/"actions.npz") as d:
        assert str(d["reference_sha"])==sha(data/"decisions.npz")
        names=d["methods"].tolist()
        actions=d["actions"]
        seed=d["layout"]
        p=int(d["fixed"])
    allrows=[]
    n=0
    for s in LAYOUTS:
        with np.load(folder/f"{s}.npz") as f,np.load(data/"support"/f"{s}.npz") as supportdata:
            assert str(f["action_sha"])==digest
            allrows.append((f["outcomes"],f["flags"],supportdata["endpoints"]))
            n+=int(f["trials"])
    y,flag,ends=map(np.concatenate,zip(*allrows))
    with np.load(data/"decisions.npz") as f,np.load(data/"score"/"scores.npz") as b:
        goals=f["goals"]
        old=b["methods"].tolist()
        add=["fixed_free","fixed_grid","distance_free","direct_free"]
        v=[old.index(k) for k in add]
        raw=b["original"]
        assert np.all(f["probes"][:,v]==p)
        bad=b["bad_support"][:,old.index("fixed_free")]
        _,valid=score_hold(y,flag,goals[:,None])
        ok=np.concatenate([valid & ~bad[:,None,None],b["strict"][:,v]],axis=1)
        new=np.concatenate([novel(actions),b["new"][:,v]],axis=1)
        names+=add
    assert len(seed)==len(LAYOUTS)*WORLDS
    distance=np.linalg.norm(np.concatenate([ends,raw[:,:,:2]],axis=1)[:,None]-goals[:,:,None],axis=-1)
    # Count only goals that every original endpoint misses, even if an
    # endpoint itself was unsafe or would also fail the hold condition.
    outside=distance.min(-1)>RADIUS_MM
    both=ok.all(-1)
    table={}
    for i,k in enumerate(names):
        table[k]=dict(both=int(both[:,i].sum()),success=int(ok[:,i].sum()),
                      issued_new=int(new[:,i].sum()),outside=int((ok[:,i]&outside).sum()),
                      outside_and_new=int((ok[:,i]&outside&new[:,i]).sum()))
    changes={}
    for a,b in [("fixed_free","direct_trajectory"),("fixed_free","grid20"),
                ("free20","grid20"),("free20","direct_full20"),("free20","fixed_free"),
                ("direct_trajectory","direct_free"),("grid20","fixed_grid")]:
        x=both[:,names.index(a)];y=both[:,names.index(b)]
        changes[a+"-"+b]=dict(interval=bootstrap(seed,x.astype(float)-y),
                          rescued=int((x&~y).sum()),lost=int((~x&y).sum()))
    metrics=dict(decision_sha=digest,trials=n,strict_outside=int(outside.sum()),
                 methods=table,diffs=changes,issues=int(flag.any(-1).sum()))
    (folder/"results.json").write_text(json.dumps(metrics,indent=2,allow_nan=False)+"\n")
    print(json.dumps(metrics,indent=1))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("folder",type=Path)
    cli.add_argument("--workers",type=int,default=4)
    a=cli.parse_args()
    if not (a.folder/"actions.npz").exists():
        candidates(a.root,a.folder)
    run(a.root,a.folder,a.workers)
    report(a.root,a.folder)
