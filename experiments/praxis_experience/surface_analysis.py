"""Infer how an object responds, choose an experiment, then receive a goal.

Each training row contains a *group* of movements from restores of a common
starting state. At test time the predictor sees only the layout, routine
response, and one additional chosen response. Other test outcomes are kept
in the scorer. All distances are in millimetres. This is scripted physics.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from surface import CASES, design, PROBES, QUERY

NPROBE=len(PROBES)
Q0=NPROBE+1
GOALS=np.array([[85.,0.],[115.,0.]])
TOL=8.
TICKS=[3,5,7,10,14,20]
PENALTY=250.


@dataclass(frozen=True)
class Panel:
    layout: np.ndarray
    trace: np.ndarray
    endpoint: np.ndarray
    drift: np.ndarray
    flags: np.ndarray
    crossed: np.ndarray
    seed: np.ndarray
    world: np.ndarray
    moves: np.ndarray

    @property
    def geom(self):
        return self.layout[:,[0,1,4]]


def load_panel(directory,split):
    directory=Path(directory)
    first,n=CASES[split]
    worlds,moves=design(split)
    files=[directory/f"scene_{s}.npz" for s in range(first,first+n)]
    assert set(directory.glob("scene_*.npz"))==set(files)
    found=set()
    groups=[]
    for k,path in enumerate(files):
        with np.load(path,allow_pickle=False) as f:
            assert int(f["seed"])==first+k and str(f["split"])==split
            np.testing.assert_array_equal(f["moves"],moves)
            np.testing.assert_array_equal(f["worlds"],worlds)
            assert f["traces"].shape==(len(worlds),len(moves),21,6)
            assert f["flags"].shape==(len(worlds),len(moves),5)
            fingerprint=(str(f["start_sha"]),str(f["command_sha"]))
            assert fingerprint not in found
            found.add(fingerprint)
            groups.append((np.tile(f["layout"],(len(worlds),1)),f["traces"],f["outcomes"],
                           f["flags"].astype(bool),f["cross"].astype(bool)))
    layout,trace,outcome,flags,crossed=map(np.concatenate,zip(*groups))
    assert all(np.isfinite(x).all() for x in (layout,trace,outcome))
    return Panel(layout,trace.astype(float),outcome[:,:,:2],outcome[:,:,2],flags,crossed,
                 np.repeat(np.arange(first,first+n),len(worlds)),np.tile(np.arange(len(worlds)),n),moves)


def response(traces,ends,mode="trajectory"):
    """Return a scaled vector per observed movement. Distances retain mm units."""
    if mode=="distance":
        return ends[...,:1]
    if mode=="endpoint":
        return ends
    if mode=="trajectory":
        x=traces[...,TICKS,:].reshape(*ends.shape[:-1],-1)
        return np.concatenate((x,ends),axis=-1)/np.sqrt(len(TICKS)+1)
    raise ValueError(mode)


def squared(a,b):
    from scipy.spatial.distance import cdist
    return cdist(a,b,"sqeuclidean")


def product(a,b):
    # Use an explicit contraction for matching floating point order across BLAS builds.
    return np.einsum("...ij,...jk->...ik",a,b,optimize=False)


def weights(loglike):
    w=np.exp(loglike-np.max(loglike,1,keepdims=True))
    return w/w.sum(1,keepdims=True)


def mix(w,x):
    return product(w,x.reshape(len(x),-1)).reshape((len(w),)+x.shape[1:])


class Experience:
    """An empirical distribution of paired responses across training layouts.

    The rows in memory have no context identifiers or physical parameters.
    A matched prior over layouts is updated by similarity of observed motions.
    """
    def __init__(self,train,mode="trajectory"):
        self.geom=train.geom
        self.scale=self.geom.std(0).clip(.0001)
        self.responses=response(train.trace[:,:Q0],train.endpoint[:,:Q0],mode)
        self.endpoint=train.endpoint
        self.mode=mode

    def layout_log(self,geom,width):
        return -squared(geom/self.scale,self.geom/self.scale)/(2*width**2)

    def update(self,logw,index,obs,noise):
        return logw-squared(obs,self.responses[:,index])/(2*noise**2)

    def forecast(self,logw):
        return mix(weights(logw),self.endpoint[:,Q0:])

    def experiments(self,logw,noise):
        """Expected reduction in trace of the covariance of future outcomes.

        For each possible probe use a local linear update under a Gaussian
        approximation to the current empirical distribution. The scoring
        code contains no target distance or test outcomes beyond the routine.
        """
        w=weights(logw)
        y=self.endpoint[:,Q0:].reshape(len(self.endpoint),-1)
        y=y-y.mean(0)
        ey=product(w,y)
        reductions=[]
        dispersions=[]
        for i in range(1,Q0):
            x=self.responses[:,i]
            # A full orthogonal rotation removes only numerically empty axes.
            xc=x-x.mean(0)
            _,s,v=np.linalg.svd(xc,full_matrices=False)
            x=product(xc,v[s>1.e-8].T)
            dx,dy=x.shape[1],y.shape[1]
            if dx==0:
                reductions.append(np.zeros(len(w)))
                dispersions.append(np.zeros(len(w)))
                continue
            ex=product(w,x)
            exx=mix(w,x[:,:,None]*x[:,None,:])
            exy=mix(w,x[:,:,None]*y[:,None,:])
            cxx=exx-ex[:,:,None]*ex[:,None,:]
            cxy=exy-ex[:,:,None]*ey[:,None,:]
            sol=np.linalg.solve(cxx+noise**2*np.eye(dx),cxy)
            reductions.append((sol*cxy).sum((1,2)))
            dispersions.append(np.trace(cxx,axis1=1,axis2=2))
        return np.array(reductions).T,np.array(dispersions).T


def observe(test,index,mode):
    # No query is a permissible input.
    if np.min(index)<0 or np.max(index)>=Q0:
        raise IndexError("The observer can read only the routine and allowed experiments")
    idx=(np.arange(len(test.seed)),index)
    return response(test.trace[idx],test.endpoint[idx],mode)


def histories(memory,test,width,noise):
    initial=memory.layout_log(test.geom,width)
    routine=memory.update(initial,0,observe(test,0,memory.mode),noise)
    return initial,routine


def run_selected(memory,test,logw,probes,noise):
    """Consume only the observations requested by the acquisition policy."""
    n=len(logw)
    assert probes.shape==(n,) and 1<=probes.min()<=probes.max()<Q0
    obs=observe(test,probes,memory.mode)
    pred=np.empty((n,len(QUERY),2))
    for i in np.unique(probes):
        use=probes==i
        posterior=memory.update(logw[use],i,obs[use],noise)
        pred[use]=memory.forecast(posterior)
    return pred


def simple_correction(prior,test,probes,rule,regularization=1.):
    """Update a shared offset, scale, or low-dimensional linear residual."""
    n=len(prior)
    rows=np.arange(n)
    inputs=np.column_stack((np.zeros(n,int),probes))
    given=prior[rows[:,None],inputs]
    actual=np.stack([observe(test,0,"endpoint"),observe(test,probes,"endpoint")],1)
    out=prior[:,Q0:]
    residual=actual-given
    if rule=="offset":
        return out+residual.mean(axis=1,keepdims=True)
    if rule=="scale":
        return out*((actual*given).sum((1,2))/np.maximum((given*given).sum((1,2)),1))[:,None,None]
    # With two observations, the ridge solution equals an RLS update with
    # identity forgetting and the same isotropic initial covariance.
    if rule=="linear":
        stroke,duration=test.moves.T
        x=np.column_stack([np.ones(len(stroke)),(stroke-100)/20.,duration-4.5,
                           (stroke/duration-22)/10])
        phi=np.concatenate((np.broadcast_to(x,prior.shape[:2]+(4,)),prior/100.),2)
        giv=phi[rows[:,None],inputs]
        theta=np.linalg.solve(product(giv,giv.transpose(0,2,1))+regularization*np.eye(2),residual)
        return out+product(product(phi[:,Q0:],giv.transpose(0,2,1)),theta)
    raise ValueError(rule)

def supervised(train,test,probes,mode):
    """Train direct map from the same past observations to the same futures."""
    from sklearn.ensemble import ExtraTreesRegressor
    def x(data,p):
        return np.column_stack((data.geom,observe(data,0,mode),observe(data,p,mode)))
    y=train.endpoint[:,Q0:].reshape(len(train.seed),-1)
    out=np.zeros((len(test.seed),y.shape[1]))
    selected=x(test,probes)
    for p in np.unique(probes):
        model=ExtraTreesRegressor(n_estimators=96,bootstrap=False,max_features=.75,
                                 min_samples_leaf=1,random_state=671+int(p),n_jobs=1)
        model.fit(x(train,p),y)
        use=probes==p
        out[use]=model.predict(selected[use])
    return out.reshape(len(test.seed),len(QUERY),2)


def truth(test):
    actual=test.endpoint[:,Q0:]
    distances=np.linalg.norm(actual[:,None]-GOALS[None,:,None],axis=-1)
    drift=test.drift[:,None,Q0:]
    valid=~test.flags[:,None,Q0:].any(-1)
    # The last point is included in the hold. If a valid endpoint is close
    # enough to the boundary to matter, require the complete trace again.
    if ((distances<=TOL)&(distances+drift>TOL)&valid).any():
        raise RuntimeError("Ambiguous hold. Retain the substep trace for exact scoring")
    hit=(distances+drift<=TOL)&valid
    costs=np.where(valid,distances,PENALTY)
    return distances,costs,hit,valid[:,0]


def score(test,prediction):
    d,cost,hit,valid=truth(test)
    est=np.linalg.norm(prediction[:,None]-GOALS[None,:,None],axis=-1)
    choice=np.argmin(est,-1)
    rows=np.arange(len(choice))
    idx=(rows[:,None],np.arange(len(GOALS)),choice)
    error=np.linalg.norm(prediction-test.endpoint[:,Q0:],axis=-1)
    result=dict(error=error.mean(-1),success=hit[idx].mean(1),
                both=hit[idx].all(1),miss=d[idx].mean(1),
                regret=(cost[idx]-cost.min(2)).mean(1),
                invalid=(~valid[rows[:,None],choice]).mean(1))
    for k,goal in enumerate(GOALS):
        result["hit"+str(int(goal[0]))]=hit[idx][:,k]
    return result,choice


def dev_select(train,dev):
    """Use the development prediction error averaged over ALL fixed probes."""
    params={}
    grid=[]
    for mode in ["trajectory","distance","endpoint"]:
        memory=Experience(train,mode)
        for width in [.5,1.25,4.]:
            for noise in [.4,1.,2.,4.,8.]:
                _,first=histories(memory,dev,width,noise)
                per=[]
                for p in range(1,Q0):
                    pp=np.full(len(first),p,int)
                    prediction=run_selected(memory,dev,first,pp,noise)
                    per.append(score(dev,prediction)[0]["error"].mean())
                grid.append(dict(mode=mode,width=width,noise=noise,
                          validation_error_mm=float(np.mean(per)),
                          per_probe_error_mm=per,fixed_probe=int(np.argmin(per)+1)))
        params[mode]=min((v for v in grid if v["mode"]==mode),key=lambda r:r["validation_error_mm"])
    cfg=params["trajectory"]
    memory=Experience(train)
    initial,routine=histories(memory,dev,cfg["width"],cfg["noise"])
    active=memory.experiments(routine,cfg["noise"])[0].argmax(1)+1
    prior=mix(weights(initial),memory.endpoint)
    def evaluate(r):
        return score(dev,simple_correction(prior,dev,active,"linear",r))[0]["error"].mean()
    params["ridge"]=min([.001,.01,.1,1.,10.],key=evaluate)
    return params,grid


def ambiguity(data):
    """Exact ties refer to the saved 21 camera-rate physical trajectories."""
    _,_,hit,_=truth(data)
    out=dict(ambiguous=0,distinct_targets=0,incompatible=0,changed_future=0)
    for seed in np.unique(data.seed):
        subset=np.where(data.seed==seed)[0]
        first=np.column_stack((data.trace[subset,0].reshape(len(subset),-1),
                               data.endpoint[subset,0]))
        _,u=np.unique(first,axis=0,return_inverse=True)
        for v in np.unique(u):
            ind=subset[u==v]
            if len(ind)<2:
                continue
            out["ambiguous"]+=len(ind)
            if np.any(np.ptp(data.endpoint[ind,Q0:],axis=0)>1.):
                out["changed_future"]+=len(ind)
            for g in range(len(GOALS)):
                a=hit[ind,g]
                if len(np.unique(a,axis=0))>1:
                    out["distinct_targets"]+=len(ind)
                if a.any(1).all() and not a.all(0).any():
                    out["incompatible"]+=len(ind)
    return out


def bootstrap(seed,values,repeats=10000):
    # Cluster every physical setting, probe, query and goal by the layout seed.
    means=np.stack([values[seed==s].mean(0) for s in np.unique(seed)])
    rng=np.random.default_rng(640921)
    samples=means[rng.integers(0,len(means),(repeats,len(means)))].mean(1)
    return np.r_[means.mean(),np.quantile(samples,[.025,.975])].tolist()


def evaluate(train,test,params,out):
    n=len(test.seed)
    assert not set(train.seed)&set(test.seed)
    assert {tuple(r) for r in train.geom}.isdisjoint({tuple(r) for r in test.geom})
    memory=Experience(train)
    cfg=params["trajectory"]
    noise=cfg["noise"]
    initial,routine=histories(memory,test,cfg["width"],noise)
    prior=mix(weights(initial),memory.endpoint)
    red,unc=memory.experiments(routine,noise)
    active=1+red.argmax(1)
    fixed=cfg["fixed_probe"]
    methods={}
    selections={}
    forecasts={}

    def record(name,prediction):
        assert np.isfinite(prediction).all()
        methods[name],selections[name]=score(test,prediction)
        forecasts[name]=prediction

    record("prior",prior[:,Q0:])
    record("routine",memory.forecast(routine))
    for p in range(1,Q0):
        record(f"probe_{p}",run_selected(memory,test,routine,np.full(n,p),noise))
    methods["random"]={k:np.mean([methods[f"probe_{i}"][k] for i in range(1,Q0)],axis=0)
                       for k in methods["routine"]}
    record("fixed",forecasts[f"probe_{fixed}"])
    record("disagreement",run_selected(memory,test,routine,1+unc.argmax(1),noise))
    record("active",run_selected(memory,test,routine,active,noise))
    for rule in ["offset","scale","linear"]:
        record(rule,simple_correction(prior,test,active,rule,params["ridge"]))
    for mode in ["distance","endpoint"]:
        m=Experience(train,mode)
        par=params[mode]
        _,first=histories(m,test,par["width"],par["noise"])
        record(mode,run_selected(m,test,first,active,par["noise"]))
    # The direct discriminative learner sees the same selected experiment.
    record("trees",supervised(train,test,active,"trajectory"))
    record("trees_distance",supervised(train,test,active,"distance"))
    # Deliberately supply *both* histories from a different world in the same
    # layout. A cyclic permutation preserves each empirical marginal exactly.
    ids=np.arange(n)
    wrong=np.empty_like(ids)
    for seed in np.unique(test.seed):
        rows=ids[test.seed==seed]
        wrong[rows]=np.roll(rows,1+int(seed)%(len(rows)-1))
    assert np.all(test.seed[wrong]==test.seed) and np.all(test.world[wrong]!=test.world)
    record("swapped",forecasts["active"][wrong])

    _,_,hit,valid=truth(test)
    summaries={name:{k:float(np.mean(v)) for k,v in data.items()} for name,data in methods.items()}
    diffs={}
    active_ok=hit[np.arange(n)[:,None],np.arange(len(GOALS)),selections["active"]]
    for name,m in methods.items():
        if name=="active":
            continue
        diffs[name]={k:bootstrap(test.seed,methods["active"][k].astype(float)-m[k])
                     for k in ("error","success","regret")}
        if name in selections:
            other=hit[np.arange(n)[:,None],np.arange(len(GOALS)),selections[name]]
            diffs[name]["rescued"]=int(np.sum(active_ok&~other))
            diffs[name]["broken"]=int(np.sum(other&~active_ok))
    summary=dict(params=params,layouts=len(np.unique(test.seed)),cases=n,goals=GOALS.tolist(),
                 probes=PROBES,queries=QUERY,tolerance=TOL,methods=summaries,active_minus=diffs,
                 hit_possible=int(hit.any(-1).sum()),both_possible=int(hit.any(-1).all(-1).sum()),
                 ambiguous=ambiguity(test),flags=test.flags.sum((0,1)).tolist(),
                 unknown_world_cases=int(np.sum(test.world!=0)),
                 query_invalid=int((~valid).sum()),active_counts=np.bincount(active,minlength=Q0)[1:].tolist(),
                 probe_invalid=int(test.flags[np.arange(n),active].any(1).sum()),
                 routine_invalid=int(test.flags[:,0].any(1).sum()),
                 exactly_same_inputs_different_probe=0,
                 split_seeds=[int(test.seed.min()),int(test.seed.max())])
    # Verify identical routine histories within a layout select identical probes.
    for seed in np.unique(test.seed):
        indexes=np.where(test.seed==seed)[0]
        _,labels=np.unique(observe(test,0,"trajectory")[indexes],axis=0,return_inverse=True)
        for label in np.unique(labels):
            assert np.ptp(active[indexes[labels==label]])==0
    out.mkdir(parents=True,exist_ok=False)
    (out/"results.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    np.savez_compressed(out/"predictions.npz",scene=test.seed,world=test.world,chosen_probe=active,
                        information=red,uncertainty=unc,truth=test.endpoint[:,Q0:],can_hit=hit,
                        **forecasts)
    with (out/"paired.csv").open("w",newline="") as f:
        keys=list(methods["active"])
        w=csv.writer(f)
        w.writerow(["scene","world","chosen_probe","method",*keys,"choice85","choice115"])
        for i in range(n):
            for method,results in methods.items():
                choice=selections[method][i].tolist() if method in selections else ["",""]
                w.writerow([test.seed[i],test.world[i],active[i],method,*[float(results[k][i]) for k in keys],*choice])
    for name,row in summaries.items():
        print(name,"err, hit, miss, regret",*(round(row[k],4) for k in ("error","success","miss","regret")))
    print("Ambiguity",summary["ambiguous"],"choices",summary["active_counts"])
    return summary


def sha(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("split",choices=["dev","test"])
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--frozen",type=Path)
    a=p.parse_args()
    code={Path(s).name:sha(s) for s in [__file__,Path(__file__).with_name("surface.py")]}
    train=load_panel(a.root/"surf-fit","fit")
    if a.split=="dev":
        dev=load_panel(a.root/"surf-dev","dev")
        params,grid=dev_select(train,dev)
        freeze=dict(code=code,params=params,grid=grid)
        evaluate(train,dev,params,a.out)
        (a.out/"frozen.json").write_text(json.dumps(freeze,indent=2,allow_nan=False)+"\n")
    else:
        freeze=json.loads(a.frozen.read_text())
        if code!=freeze["code"]:
            raise ValueError("Evaluation or generator source changed after configuration selection")
        test=load_panel(a.root/"surf-test","test")
        evaluate(train,test,freeze["params"],a.out)


if __name__=="__main__":
    main()
