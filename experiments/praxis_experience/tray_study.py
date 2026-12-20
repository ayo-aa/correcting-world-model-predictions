"""Select controls on development worlds and evaluate fresh sliding-tray worlds.

Primary outcome: success on both late objectives from independent resets.
Primary acquisition: variance reduction in withheld movement and stick outcomes.
The strongest predetermined pair and a two-branch hand-designed policy use
development objective scores. The active rule itself receives no goal scores.

References for the experimental choices include Bickford Smith et al. (2023)
on prediction-oriented acquisition, ASID (2024) on active system identification,
and arXiv:2502.17221 on sliding manipulation. This finite-memory experiment
uses squared-error reduction. It does not implement the original papers.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from tray_physics import (PROBES,FIRST,RESOLUTION,V0,SPEED_RANGE,COMMAND_RANGE,
                          EVALUATE,EVALUATE_SPEED,TOLERANCE,EFFICIENCY,REFERENCE,
                          integrate_test,generate,goals,observations,reference_library)
from tray_memory import Library,metrics,POLICIES

SECOND=[k for k in range(len(PROBES)) if k!=FIRST]
NAMES=["prior","first","fixed","fixed_pair","switch","hard","predictive","motion_only",
       "differences","entropy","uncertainty","shuffled","physical","physical_fixed"]
PRIMARY="predictive"


def file_sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def identity():
    return {f:file_sha(Path(__file__).with_name(f)) for f in
              ("tray_study.py","tray_memory.py","tray_physics.py")}


def physical(readings,choice,target):
    """Invert travel under constant friction using two measured slides.

    The physical baseline knows the training ranges and mechanical equations.
    Each nonzero slip identifies a kinetic deceleration estimate. Static
    deceleration lies between the largest sticking and smallest sliding trials.
    """
    rows=np.arange(len(readings))
    selected=np.column_stack((np.full(len(rows),FIRST),choice))
    a=readings[rows[:,None],selected]*RESOLUTION
    gain=a[:,:,0].mean(1)
    slide=a[:,:,1]
    force=a[:,:,0]*PROBES[selected]
    active=slide>0.
    k=1./(1./force+.002*slide/V0**2)
    any_slip=active.any(1)
    known=(k*active).sum(1)/np.maximum(1,active.sum(1))
    low=np.maximum(1.55,np.max(np.where(active,0.,force),axis=1))
    high=np.minimum(6.45,np.min(np.where(active,force,10.),axis=1))
    low=np.where(any_slip,np.maximum(low,known/.96),low)
    high=np.where(any_slip,np.minimum(high,known/.58),high)
    static=(low+high)/2
    kinetic=np.where(any_slip,known,static*.77)
    acceleration=EVALUATE[None,:]*gain[:,None]
    stable=acceleration<=static[:,None]
    stop=500.*EVALUATE_SPEED**2/acceleration
    displacement=np.where(stable,0.,500.*EVALUATE_SPEED**2*np.maximum(
                          0.,1./kinetic[:,None]-1./acceleration))
    transport=(.5*(1.+EFFICIENCY)*static/gain).clip(*COMMAND_RANGE)
    hard=np.full(len(rows),COMMAND_RANGE[1])
    denom=500.*np.maximum(1.e-6,1./kinetic-1./(gain*hard))
    speed=np.sqrt(target/denom).clip(*SPEED_RANGE)
    return (transport,hard,speed),(stop,displacement,stable.astype(float))


def actual_score(world,objectives,commands):
    a,b,v=commands
    va,d=objectives
    return world.grade(a,va,b,v,d)


def development(folder):
    folder.mkdir(exist_ok=False,parents=True)
    lib=Library(*reference_library())
    obs=observations("development")
    first=obs[:,FIRST]
    policy=lib.hypotheses(first)
    world=generate("development")
    demand=goals("development")
    query=world.outcome(EVALUATE,EVALUATE_SPEED)
    group=first[:,1]>0
    pairs=[]
    fixed={}
    for a,b in combinations(range(len(PROBES)),2):
        beliefs=lib.responses(obs,a,b)
        commands=lib.plan(beliefs,demand[1])
        score=actual_score(world,demand,commands)
        row=dict(pair=[a,b],joint=int(score["joint"].sum()),
              success_if_still=int(score["joint"][~group].sum()),
              success_if_slid=int(score["joint"][group].sum()),
              a=int(score["transport"].sum()),b=int(score["delivery"].sum()))
        if FIRST in (a,b):
            q=metrics(beliefs,query)
            row["mae_mm"]=float(q["mae_mm"].mean())
            row["brier"]=float(q["stable_brier"].mean())
            fixed[b if a==FIRST else a]=row
        pairs.append(row)
        # Each pair is used once on development. Bound memory retained for
        # previously seen contexts during this exhaustive search.
        lib.cache.clear()
        lib.index.pop((a,b),None)
        if len(pairs)%10==0:print("Scored pairs",len(pairs),flush=True)
    fixed_pair=max(pairs,key=lambda r:r["joint"])["pair"]
    best=max(SECOND,key=lambda p:fixed[p]["joint"])
    switch=[max(SECOND,key=lambda p:fixed[p][k]) for k in ["success_if_still","success_if_slid"]]
    choices=dict(fixed_pair=fixed_pair,fixed=best,switch=switch)
    counts={}
    for name,indices in policy.items():
        beliefs=lib.responses(obs,FIRST,indices)
        score=actual_score(world,demand,lib.plan(beliefs,demand[1]))
        counts[name]=dict(joint=int(score["joint"].sum()),choices=np.bincount(indices,minlength=len(PROBES)).tolist())
    cfg=dict(code=identity(),integration=integrate_test(),primary=PRIMARY,controls=choices,
          objectives=["fast_stable_stop","deliberate_slide"],worlds=len(world),
          query_speed=EVALUATE_SPEED,queries=EVALUATE.tolist(),probes=PROBES.tolist(),
          initial=FIRST,tolerance_mm=TOLERANCE,efficiency=EFFICIENCY,
          eligible_probes=SECOND,library_size=len(lib.codes),initial_slid=int(group.sum()),
          development_adaptive=counts,development_pairs=pairs,exponent=lib.power)
    (folder/"frozen.json").write_text(json.dumps(cfg,indent=2,allow_nan=False)+"\n")
    print("Development",choices,"fixed",fixed[best],"adaptive",counts,flush=True)
    return cfg


def paired(a,b,seed=330416):
    """All settings are independent, with two matched outcomes per setting."""
    x=a.astype(float)-b.astype(float)
    r=np.random.default_rng(seed)
    n=len(x)
    vals=[]
    for _ in range(32):
        vals.append(x[r.integers(0,n,size=(128,n))].mean(1))
    lo,hi=np.quantile(np.concatenate(vals),[.025,.975])
    up=int((x>0).sum());down=int((x<0).sum())
    return dict(delta=float(x.mean()),ci=[float(lo),float(hi)],up=up,down=down,
                paired_sign_p=float(binomtest(up,up+down).pvalue) if up+down else 1.)


def assigned(lib,first,controls):
    n=len(first)
    chosen=lib.hypotheses(first)
    fixed=np.full(n,controls["fixed"],int)
    split=np.asarray(controls["switch"])[(first[:,1]>0).astype(int)]
    a,b=controls["fixed_pair"]
    history={"prior":(None,None),"first":(FIRST,None),"fixed":(FIRST,fixed),
          "fixed_pair":(a,np.full(n,b)),"switch":(FIRST,split),"hard":(FIRST,np.full(n,len(PROBES)-1))}
    history.update({name:(FIRST,c) for name,c in chosen.items()})
    history.update({f"second_{j}":(FIRST,np.full(n,j)) for j in SECOND})
    return history


def permuted(obs,choices):
    """Supply a different second response from a case with the same first reading."""
    from tray_memory import grouped
    new=obs.copy()
    for ids in grouped(obs[:,FIRST]):
        assert len(set(choices[ids]))==1
        new[ids,choices[ids]]=obs[np.roll(ids,1),choices[ids]]
    return new


def forecast_bank(lib,obs,history):
    chosen=history[PRIMARY][1]
    cache={k:lib.responses(obs,p,q) for k,(p,q) in history.items()}
    other=permuted(obs,chosen)
    cache["shuffled"]=lib.responses(other,FIRST,chosen)
    return cache


def prediction_loss(yhat,truth):
    stop,move=truth
    x,y,z=yhat
    e=y-move
    m=e.shape[1]
    change=np.sum(np.sort(e,axis=1)*(2*np.arange(m)-m+1),axis=1)*2/(m*(m-1))
    return dict(mae_mm=np.abs(e).mean(1),mse_mm2=(e**2).mean(1),contrast_mae=change,
                 stable_brier=((z-(move==0.))**2).mean(1),stop_mae_mm=np.abs(x-stop).mean(1))


def acquisition(folder,part,lib,obs,cfg):
    """Commit probe choices before generation of test objectives."""
    choices=assigned(lib,obs[:,FIRST],cfg["controls"])
    probes={k:(v if v is not None else np.full(len(obs),-1)) for k,(_,v) in choices.items()}
    response={k:(obs[np.arange(len(obs)),v] if np.min(v)>=0 else np.zeros_like(obs[:,0])) for k,v in probes.items()}
    f=folder/"investigations.npz"
    np.savez_compressed(f,methods=list(probes),first=obs[:,FIRST],probes=np.stack(list(probes.values()),1),
         responses=np.stack(list(response.values()),1),scores=np.stack([lib.choose(x)[1] for x in obs[:,FIRST]]),
         initial=np.array([(-1 if a is None else a) for a,_ in choices.values()]),
         active_rules=POLICIES,split=part)
    return choices,file_sha(f)


def run(part,folder,frozen):
    cfg=json.loads(frozen.read_text())
    if cfg["code"]!=identity():raise RuntimeError("Source changed after development")
    folder.mkdir(parents=True,exist_ok=False)
    lib=Library(*reference_library())
    obs=observations(part)
    n=len(obs)
    history,probe_hash=acquisition(folder,part,lib,obs,cfg)
    beliefs=forecast_bank(lib,obs,history)
    print("Beliefs",part,len(lib.cache),"posterior groups",flush=True)
    # No objective is sampled until the memory updates for every method finish.
    objectives=goals(part)
    commands={k:lib.plan(rows,objectives[1]) for k,rows in beliefs.items()}
    physics_predictions={}
    for k,method in [("physical",PRIMARY),("physical_fixed","fixed")]:
        commands[k],physics_predictions[k]=physical(obs,history[method][1],objectives[1])
    proposed=np.stack([np.stack(v,-1) for v in commands.values()],axis=1)
    assert np.isfinite(proposed).all()
    assert not set(REFERENCE).intersection(np.unique(proposed[:,0,0]))
    f=folder/"commands.npz"
    np.savez_compressed(f,methods=list(commands),commands=proposed,entry_speed=objectives[0],
              target=objectives[1],probe_hash=probe_hash,config=file_sha(frozen))
    fingerprint=file_sha(f)
    # Only the grader accesses hidden settings and counterfactual scores.
    settings=generate(part)
    truth=settings.outcome(EVALUATE,EVALUATE_SPEED)
    outcomes={k:actual_score(settings,objectives,c) for k,c in commands.items()}
    statistics={k:metrics(v,truth) for k,v in beliefs.items()}
    for k,val in physics_predictions.items():
        statistics[k]=prediction_loss(val,truth)
    result={k:dict(**v,**statistics[k]) for k,v in outcomes.items()}
    shared=[k for k in result["first"] if k not in ("support","exact")]
    result["uniform"]={k:np.mean([result[f"second_{i}"][k] for i in SECOND],0) for k in shared}
    group=obs[:,FIRST,1]>0
    rows={}
    for name,data in result.items():
        rows[name]=dict(means={k:float(v.mean()) for k,v in data.items()},
                      joint=float(data["joint"].sum()),
                      a=float(data["transport"].sum()),b=float(data["delivery"].sum()),
                      no_initial_slide=float(data["joint"][~group].mean()),
                      initial_slide=float(data["joint"][group].mean()))
        if name in beliefs:
            rows[name]["sparse"]=int((data["exact"]<lib.minimum).sum())
    differences={}
    comparisons=[(PRIMARY,k) for k in ["prior","first","fixed","fixed_pair","switch","uncertainty",
                   "motion_only","differences","entropy","hard","shuffled","physical","uniform"]]
    comparisons+=[("motion_only","fixed"),("physical","physical_fixed"),("entropy","fixed_pair"),
                  ("switch","fixed_pair")]
    for a,b in comparisons:
        differences[a+"-"+b]={k:paired(result[a][k],result[b][k]) for k in
                            ("joint","transport","delivery","mae_mm","contrast_mae","stable_brier")}
    _,max_slide=settings.outcome(np.array([COMMAND_RANGE[1]]),SPEED_RANGE[1])
    feasible=int((max_slide[:,0]>=objectives[1]-TOLERANCE).sum())
    report=dict(n=n,first_slid=int(group.sum()),methods=rows,differences=differences,part=part,
                feasible_upper_bound=feasible,probe_hash=probe_hash,commands_sha=fingerprint,
                calibration_hash=file_sha(frozen),choices={k:np.bincount(history[k][1],
                minlength=len(PROBES)).tolist() for k in POLICIES})
    (folder/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    np.savez_compressed(folder/"scores.npz",methods=list(result),
         **{k:np.column_stack([row[k] for row in result.values()]) for k in shared})
    for k in NAMES+["uniform"]:
        print(k,*[round(rows[k][i],2) for i in ("joint","a","b")],
              round(rows[k]["means"]["mae_mm"],3),round(rows[k]["means"]["stable_brier"],4),flush=True)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("part",choices=["development","test","nonlinear","noisy"])
    p.add_argument("folder",type=Path)
    p.add_argument("--frozen",type=Path)
    a=p.parse_args()
    if a.part=="development":development(a.folder)
    else:run(a.part,a.folder,a.frozen)
