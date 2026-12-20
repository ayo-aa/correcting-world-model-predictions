"""Falsification tests for the controlled tray example on a fresh set of worlds.

Score all preselected pairs, response-based heuristics and uncertainty methods
with one estimator and planner. Vary the tolerance for braking below the
friction boundary. Separately specify an external stopping line that ignores
the true boundary. In each experiment the agent chooses both probes before
receiving the goal. Independent simulator states allow matched evaluation.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from itertools import combinations

import numpy as np
from tray_physics import (PROBES, FIRST, BRAKES, EVALUATE, EVALUATE_SPEED,
    V0, RESOLUTION, TARGET_RANGE, Worlds, reference_library)
from tray_study import file_sha, paired, identity, prediction_loss
from tray_memory import Library, POLICIES, interpolate

WORLD_SEED=422507481
GOAL_SEED=307817094
N=4096
TESTS=(.60,.70,.75,.80,.85,.90,.95)


def generate():
    rng=np.random.default_rng(WORLD_SEED)
    static=rng.uniform(1.55,6.45,N)
    gain=rng.uniform(.85,1.15,N)
    ratio=rng.uniform(.58,.96,N)
    return Worlds(gain,static,static*ratio,np.zeros(N))


def fresh_goals():
    r=np.random.default_rng(GOAL_SEED)
    speed=r.uniform(.36,.78,N)
    target=r.uniform(*TARGET_RANGE,N)
    minimum=r.uniform(1.55,6.45,N)
    # Distance implied by a uniform, externally specified deceleration.
    line=500.*speed**2/minimum
    return speed,target,line


def midpoint(first,sensor):
    """Use a friction bound if the parcel slips. Otherwise probe strongly."""
    gain,slip=(sensor*RESOLUTION).T
    force=gain*PROBES[first]
    k=1./(1./force+.002*slip/V0**2)
    lo=np.maximum(1.55,k/.96)
    hi=np.minimum(np.minimum(6.45,force),k/.58)
    desired=np.where(slip>0,.5*(lo+hi)/gain,6.35)
    d=np.abs(desired[:,None]-PROBES)
    d[:,first]=np.inf
    return d.argmin(1)


def policies(mem,obs,settings):
    n=len(obs)
    scores=np.stack([mem.choose(v)[1] for v in obs[:,FIRST]])
    scores[:,FIRST,:]=-np.inf
    result={k:(FIRST,v) for k,v in zip(POLICIES,scores.argmax(1).T)}
    for first in (FIRST,len(PROBES)-1):
        result["mid_"+str(first)]=(first,midpoint(first,obs[:,first]))
    result["switch"]=(FIRST,np.array(settings["switch"])[(obs[:,FIRST,1]>0).astype(int)])
    a,b=settings["fixed_pair"]
    result["fixed_pair"]=(a,np.full(n,b))
    assert all((j!=i).all() for i,j in result.values())
    return result


def plan(mem,obs,a,choices,goals,extra=True):
    """Plan both transport variants with the same empirical posterior draws."""
    speed,target,line=goals
    beliefs=mem.responses(obs,a,choices)
    primary,b,v=mem.plan(beliefs,target)
    commands={"primary":primary,"delivery":b,"speed":v}
    if extra:
        command=np.empty((len(obs),len(TESTS)+1))
        clusters={}
        for row,belief in enumerate(beliefs):
            clusters.setdefault(id(belief),[]).append(row)
        stops=interpolate(mem.stop,BRAKES)
        for indices in clusters.values():
            i=indices[0]
            pos,exact=mem.posterior((a,int(choices[i])),np.r_[obs[i,a],obs[i,choices[i]]])
            assert len(pos)==beliefs[i].n and exact==beliefs[i].exact
            limit=mem.boundary[pos,None]
            safe=BRAKES<=limit
            for j,e in enumerate(TESTS):
                count=(safe&(BRAKES>=e*limit)).sum(0)
                command[indices,j]=BRAKES[-1-np.argmax(count[::-1])]
            # Break probability ties in favor of the safer lower brake.
            cap=line[indices]*(V0/speed[indices])**mem.stop_power
            counts=np.stack([np.searchsorted(np.sort(col[mask]),cap,side="right")
                      for col,mask in zip(stops[pos].T,safe.T)],axis=1)
            command[indices,-1]=BRAKES[counts.argmax(1)]
        np.testing.assert_array_equal(command[:,TESTS.index(.85)],primary)
        commands.update(transport=command)
    pred=tuple(np.stack([getattr(h,k) for h in beliefs]) for k in ("stop","slide","stable"))
    return commands,pred


def grade(w,cmd,goals):
    speed,target,line=goals
    a=cmd["primary"]
    score=w.grade(a,speed,cmd["delivery"],cmd["speed"],target)
    data={k:score[k] for k in ("joint","transport","delivery","safe","delivery_error")}
    if "transport" in cmd:
        alt=cmd["transport"]
        stopped,moved=w.outcome(alt,speed[:,None])
        for i,k in enumerate(TESTS):
            ok=(w.acceleration(alt)[:,i]>=k*w.best_safe())&(moved[:,i]==0)
            data[f"joint_{k:.2f}"]=ok&score["delivery"]
        np.testing.assert_array_equal(score["joint"],data["joint_0.85"])
        data["line"]=(stopped[:,-1]<=line)&(moved[:,-1]==0.)
        data["line_joint"]=data["line"]&score["delivery"]
    return data


def run(frozen,folder):
    cfg=json.loads(frozen.read_text())
    assert cfg["code"]==identity()
    assert list(PROBES)==cfg["probes"] and cfg["initial"]==FIRST
    folder.mkdir(parents=True,exist_ok=False)
    lib=Library(*reference_library())
    hidden=generate()
    obs=hidden.calibrations()
    probes=policies(lib,obs,cfg["controls"])
    pairs=list(combinations(range(len(PROBES)),2))
    meta=dict(critical=TESTS,n=N,world_seed=WORLD_SEED,goal_seed=GOAL_SEED,
              development=file_sha(frozen),source=file_sha(__file__),fixed_pairs=pairs,
              primary_rule="predictive",primary_criterion=.85,probes=PROBES.tolist(),
              second_must_differ=True)
    (folder/"protocol.json").write_text(json.dumps(meta,indent=2)+"\n")
    start={k:np.column_stack((np.full(len(obs),a),b)) for k,(a,b) in probes.items()}
    np.savez_compressed(folder/"probes.npz",**start)
    goals=fresh_goals()
    held=hidden.outcome(EVALUATE,EVALUATE_SPEED)
    planned={}
    results={}
    for name,(a,b) in probes.items():
        cmd,forecast=plan(lib,obs,a,b,goals)
        planned.update({name+"_"+k:v for k,v in cmd.items()})
        results[name]={**grade(hidden,cmd,goals),**prediction_loss(forecast,held)}
        print(name,*[int(results[name][k].sum()) for k in
                    ["joint","transport","delivery","line_joint"]],flush=True)
    np.savez_compressed(folder/"planned.npz",**planned,target=goals[1],speed=goals[0],line=goals[2])
    # Exhaustively evaluate the fixed controls on the same worlds for an
    # optimistic upper comparison. This choice uses the answers retrospectively.
    fixed=[]
    for i,(a,b) in enumerate(pairs):
        cmd,pred=plan(lib,obs,a,np.full(N,b),goals,extra=False)
        row=grade(hidden,cmd,goals)
        fixed.append(np.column_stack([row[k] for k in ("joint","transport","delivery")]))
        if [a,b]==cfg["controls"]["fixed_pair"]:
            np.testing.assert_array_equal(row["joint"],results["fixed_pair"]["joint"])
        lib.cache.clear();lib.index.pop((a,b),None)
        if i%10==9:print(i+1,"pairs",flush=True)
    matrix=np.stack(fixed,axis=1)
    np.savez_compressed(folder/"fixed.npz",scores=matrix,pairs=pairs)
    counts=matrix.sum(0)
    metrics=("joint","transport","delivery")
    best={k:dict(indices=pairs[j],count=int(counts[j,q]))
          for q,(j,k) in enumerate(zip(counts.argmax(0),metrics))}
    data={k:np.column_stack([r[k] for r in results.values()]) for k in results["predictive"]}
    np.savez_compressed(folder/"scores.npz",names=list(results),**data)
    feasible=(500.*goals[0]**2/hidden.best_safe()<=goals[2])
    summary={name:{k:float(v.mean()) for k,v in row.items()} for name,row in results.items()}
    diffs={k:{m:paired(results["predictive"][m],v[m]) for m in ("joint","transport",
                 "delivery","line_joint","mae_mm","contrast_mae","stable_brier")}
           for k,v in results.items() if k!="predictive"}
    report=dict(n=N,means=summary,oracle_pair=best,comparison=diffs,
                line_feasible=int(feasible.sum()),protocol_sha=file_sha(folder/"protocol.json"))
    (folder/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("Best pair with hindsight",best,flush=True)
    return report


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("frozen",type=Path)
    arg.add_argument("out",type=Path)
    a=arg.parse_args()
    run(a.frozen,a.out)
