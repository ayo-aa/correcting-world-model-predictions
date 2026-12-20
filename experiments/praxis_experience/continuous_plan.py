"""Choose a calibration action, forecast movements and propose unseen strokes.

Fit predictors from the original grid. Train the calibration policy on held-out
training layouts. Both goal coordinates are generated only after the forecasts.
The scorer runs in another process and has exclusive access to test outcomes.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from continuous_physics import CALIBRATION, LAYOUTS, WORLDS, publish
from surface_analysis import Q0, QUERY, load_panel, observe, sha


@dataclass(frozen=True)
class Support:
    geom:np.ndarray
    seed:np.ndarray
    trace:np.ndarray
    endpoint:np.ndarray


def support(folder):
    rows=[]
    for s in LAYOUTS:
        with np.load(folder/"support"/f"{s}.npz",allow_pickle=False) as d:
            np.testing.assert_array_equal(d["moves"],CALIBRATION)
            assert set(d.files)=={"moves","traces","endpoints","layout"}
            assert d["traces"].shape==(WORLDS,Q0,21,6)
            rows.append((np.tile(d["layout"][[0,1,4]],(WORLDS,1)),
                         np.full(WORLDS,s),d["traces"].astype(float),d["endpoints"]))
    return Support(*map(np.concatenate,zip(*rows)))


def inputs(data,p,mode="trajectory"):
    x=[data.geom]
    if p>=0:
        x.append(observe(data,0,mode))
    if p>0:
        x.append(observe(data,p,mode))
    out=np.column_stack(x)
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite observation")
    return out


def model(p,leaf=1,trees=96):
    return ExtraTreesRegressor(n_estimators=trees,bootstrap=False,max_features=.75,
                               min_samples_leaf=leaf,random_state=671+int(p),n_jobs=1)


def targets(data):
    return data.endpoint[:,Q0:].reshape(len(data.seed),-1)


def error(actual,pred):
    return np.linalg.norm(actual-pred,axis=-1).mean(-1)


def choose_probe(train,dev,query):
    """Learn expected loss from the available history for each experiment.

    All physics variants of one layout remain in the same fold. The target is
    the expected difference in error among six experiments, averaged over 13
    movements. No future goal is involved in fitting this policy.
    """
    y=targets(train)
    folds=train.seed%4
    held=np.empty((len(train.seed),Q0-1))
    results=[]
    for p in range(1,Q0):
        x=inputs(train,p)
        for k in range(4):
            use=folds!=k
            pred=model(p).fit(x[use],y[use]).predict(x[~use]).reshape(-1,len(QUERY),2)
            held[~use,p-1]=error(train.endpoint[~use,Q0:],pred)
        val=model(p).fit(x,y).predict(inputs(dev,p)).reshape(-1,len(QUERY),2)
        results.append(float(error(dev.endpoint[:,Q0:],val).mean()))
    fixed=1+int(np.argmin(results))
    relative=held-held.mean(1,keepdims=True)
    selector=model(66,leaf=32,trees=160).fit(inputs(train,0),relative)
    costs=selector.predict(inputs(query,0))
    adaptive=1+np.argmin(costs,axis=1)
    return fixed,adaptive,costs,dict(fixed=fixed,dev_error_mm=results,
               crossfit_error_mm=held.mean(0).tolist(),folds=4,leaf_size=32,
               adaptive_counts=np.bincount(adaptive,minlength=Q0)[1:].tolist())


def forecast(train,test,probe,mode="trajectory"):
    pids=np.broadcast_to(probe,(len(test.seed),))
    out=np.empty((len(test.seed),len(QUERY),2))
    for p in np.unique(pids):
        keep=pids==p
        # Construct each observation only after the choice and only for its rows.
        piece=Support(*[getattr(test,k)[keep] for k in Support.__dataclass_fields__])
        y=model(p).fit(inputs(train,p,mode),targets(train))
        out[keep]=y.predict(inputs(piece,p,mode)).reshape(-1,len(QUERY),2)
    return out


def goal_draw(n):
    r=np.random.default_rng(188311)
    goals=np.zeros((n,2,2))
    goals[:,0,0]=r.uniform(77,94,n)
    goals[:,1,0]=r.uniform(104,124,n)
    return goals


def segments():
    """Each segment joins adjacent strokes of equal duration."""
    a=np.asarray(QUERY,float)
    left=[];right=[]
    for d in np.unique(a[:,1]):
        rows=np.flatnonzero(a[:,1]==d)
        ids=rows[np.argsort(a[rows,0])]
        left.extend(ids[:-1])
        right.extend(ids[1:])
    return np.array(left),np.array(right)


def decisions(pred,goals,interpolate):
    """Project the goal onto the forecast polyline in the 2D table plane."""
    q=np.asarray(QUERY,dtype=float)
    m=len(q)
    if interpolate:
        i,j=segments()
    else:
        i=j=np.arange(m)
    delta=pred[:,None,j]-pred[:,None,i]
    desired=goals[:,:,None]-pred[:,None,i]
    scale=np.maximum((delta**2).sum(-1),1.e-12)
    w=np.clip((delta*desired).sum(-1)/scale,0.,1.)
    endpoint=pred[:,None,i]+w[...,None]*delta
    command=q[i]+w[...,None]*(q[j]-q[i])
    choice=np.linalg.norm(endpoint-goals[:,:,None],axis=-1).argmin(-1)
    ix=np.arange(len(pred))[:,None],np.arange(goals.shape[1]),choice
    return command[ix],endpoint[ix]


def fit_direct(train,p):
    """Distill an action policy from training-only measured response curves.

    Training labels are the interpolated optima of the measured training curves.
    The policy directly chooses stroke and duration for a given history and goal.
    """
    from sklearn.ensemble import ExtraTreesClassifier
    history=inputs(train,p,"distance")
    rng=np.random.default_rng(313855)
    n=len(train.seed)
    goals=np.zeros((n,16,2))
    goals[:,:,0]=rng.uniform(77.,124.,size=goals.shape[:2])
    actions=decisions(train.endpoint[:,Q0:],goals,True)[0].reshape(-1,2)
    x=np.column_stack((np.repeat(history,goals.shape[1],axis=0),goals[:,:,0].reshape(-1)))
    cls=ExtraTreesClassifier(n_estimators=64,max_features=.85,min_samples_leaf=3,
                              random_state=445,n_jobs=1).fit(x,actions[:,1])
    models={}
    for d in np.unique(actions[:,1]):
        k=actions[:,1]==d
        models[d]=model(90+d,leaf=2,trees=64).fit(x[k],actions[k,0])
    def policy(test,g):
        z=np.column_stack((np.repeat(inputs(test,p,"distance"),g.shape[1],axis=0),
                           g[:,:,0].reshape(-1)))
        duration=cls.predict(z)
        strokes=np.empty_like(duration)
        for d,m in models.items():
            k=duration==d
            if k.any():
                strokes[k]=m.predict(z[k])
        return np.column_stack((strokes,duration)).reshape(-1,g.shape[1],2)
    return policy


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training",type=Path)
    parser.add_argument("root",type=Path)
    a=parser.parse_args()
    dst=a.root/"decisions.npz"
    if dst.exists() or (a.root/"outcomes").exists():
        raise FileExistsError("This decision set has already been frozen")
    train=load_panel(a.training/"surf-fit","fit")
    dev=load_panel(a.training/"surf-dev","dev")
    test=support(a.root)
    n=len(test.seed)
    assert not set(test.seed)&(set(train.seed)|set(dev.seed))
    assert {tuple(r) for r in test.geom}.isdisjoint({tuple(r) for r in train.geom})
    fixed,adaptive,costs,record=choose_probe(train,dev,test)
    print("Calibration selection",record,flush=True)
    forecasts={}
    choices={}
    def store(name,p,mode="trajectory"):
        choices[name]=np.broadcast_to(p,(n,))
        forecasts[name]=forecast(train,test,p,mode)
    store("prior",-1)
    store("routine",0)
    store("adaptive",adaptive)
    store("fixed",fixed)
    store("distance",fixed,"distance")
    for p in range(1,Q0):
        store(f"p{p}",p)
    assert np.array_equal(forecasts["fixed"],forecasts[f"p{fixed}"])
    # A negative control swaps histories across worlds at the same layout.
    perm=np.roll(np.arange(n).reshape(-1,WORLDS),1,axis=1).ravel()
    assert np.all(test.seed==test.seed[perm])
    choices["swapped"]=np.full(n,fixed)
    forecasts["swapped"]=forecasts["fixed"][perm]
    for k in range(n):
        np.testing.assert_allclose(forecasts["adaptive"][k],forecasts[f"p{adaptive[k]}"][k],
                                   rtol=0,atol=1.e-10)
    direct=fit_direct(train,fixed)
    publish(a.root/"forecasts.npz",layout=test.seed,relative_costs=costs,**forecasts)
    record["forecast_sha"]=sha(a.root/"forecasts.npz")
    goals=goal_draw(n)
    actions=[];names=[];obs=[];predicted=[]
    for name,y in forecasts.items():
        for interp in (False,True):
            act,end=decisions(y,goals,interp)
            actions.append(act)
            predicted.append(end)
            obs.append(choices[name])
            names.append(name+("_free" if interp else "_grid"))
    actions.append(direct(test,goals))
    names.append("direct_free")
    predicted.append(np.zeros_like(goals))
    obs.append(choices["fixed"])
    trials=np.stack(actions,axis=1)
    assert np.isfinite(trials).all()
    assert np.isin(trials[:,:,:,1],[4,5,6]).all()
    assert np.all((trials[:,:,:,0]>=66)&(trials[:,:,:,0]<=126))
    publish(dst,layout=test.seed,methods=names,actions=trials,goals=goals,
             probes=np.stack(obs,axis=1),proposed_endpoints=np.stack(predicted,axis=1))
    record["decision_sha"]=hashlib.sha256(dst.read_bytes()).hexdigest()
    record["code"]={name:sha(Path(__file__).with_name(name)) for name in
                  ["surface.py","surface_analysis.py","continuous_physics.py","continuous_plan.py"]}
    (a.root/"decision.sha256").write_text(record["decision_sha"]+"\n")
    (a.root/"plan.json").write_text(json.dumps(record,indent=2)+"\n")
    print("Frozen",trials.shape,record["decision_sha"],flush=True)


if __name__=="__main__":
    main()
