"""Plan the first experiment by anticipating the second experiment.

At a single probe the criterion is the expected reduction of normalized
future motion and sticking prediction variance. For two probes, maximize
that same quantity with the second probe chosen after the first readout.
The library contains all paired measurements in calibration worlds. No
evaluation objective appears in the acquisition criterion. Compare policies
with identical first probes and an inverse-mechanics heuristic.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from tray_physics import (PROBES,FIRST,TARGET_RANGE,EVALUATE,EVALUATE_SPEED,
                          Worlds,reference_library)
from tray_memory import Library,grouped,information
from tray_challenge import plan,grade,midpoint
from tray_study import file_sha,prediction_loss,paired

N=4096
SEED=395732677


def values(lib):
    a=lib.query/np.sqrt(2.*lib.motion_scale)
    b=lib.query_safe/np.sqrt(2.*lib.stick_scale)
    # information() averages over coordinates. Rescale to total risk one.
    return np.column_stack((a,b))*np.sqrt(2.)


class Lookahead:
    def __init__(self,lib):
        self.lib=lib
        self.y=values(lib)
        self.cached={}

    def second(self,a,reading):
        key=a,tuple(reading)
        if key not in self.cached:
            rows,_=self.lib.posterior((a,),reading)
            y=self.y[rows]
            scores=np.array([information(self.lib.codes[rows,b],y)[0]
                    if b!=a else -1. for b in range(len(PROBES))])
            self.cached[key]=(int(np.argmax(scores)),scores)
        return self.cached[key]

    def first(self):
        stages=[]
        for i in range(len(PROBES)):
            x=self.lib.codes[:,i]
            direct=information(x,self.y)[0]
            after=0.
            for g in grouped(x):
                # Score the actual second decision using the training group.
                # The decision's nearest-bin fallback can pool nearby groups.
                j=self.second(i,x[g[0]])[0]
                after+=len(g)*information(self.lib.codes[g,j],self.y[g])[0]/len(x)
            stages.append((direct,after))
        raw=np.array(stages)
        assert np.min(raw)>=-1.e-10 and np.max(raw.sum(1))<=1.+1.e-9
        return raw

    def choices(self,a,sensor):
        return np.array([self.second(a,s)[0] for s in sensor])


def design(active,obs,stages,fixed):
    strongest=len(PROBES)-1
    best=int(stages.sum(1).argmax())
    greedy=int(stages[:,0].argmax())
    rule={"lookahead":best,"greedy":greedy,"first_default":FIRST,"first_max":strongest}
    plans={k:(v,active.choices(v,obs[:,v])) for k,v in rule.items()}
    for k in set(rule.values()):
        plans[f"mid_{k}"]=(k,midpoint(k,obs[:,k]))
    plans["fixed_pair"]=(int(fixed[0]),np.full(len(obs),fixed[1]))
    assert all(np.all(a!=b) for a,b in plans.values())
    return plans


def draw():
    r=np.random.default_rng(SEED)
    g=r.uniform(.85,1.15,N)
    s=r.uniform(1.55,6.45,N)
    k=s*r.uniform(.58,.96,N)
    return Worlds(g,s,k,np.zeros(N))


def run(out,frozen):
    out.mkdir(parents=True,exist_ok=False)
    fixed=json.loads(frozen.read_text())["controls"]["fixed_pair"]
    lib=Library(*reference_library())
    agent=Lookahead(lib)
    stages=agent.first()
    print("Expected normalized risk reduction",np.round(stages,4),flush=True)
    protocol=dict(n=N,seed=SEED,development=file_sha(frozen),
              first=list(PROBES),score=stages.tolist(),best=int(stages.sum(1).argmax()),
              greedy=int(stages[:,0].argmax()),code={n:file_sha(Path(__file__).with_name(n))
              for n in ("tray_lookahead.py","tray_challenge.py","tray_memory.py","tray_physics.py")})
    (out/"protocol.json").write_text(json.dumps(protocol,allow_nan=False,indent=2)+"\n")
    w=draw()
    obs=w.calibrations()
    probe=design(agent,obs,stages,fixed)
    actions={k:np.column_stack((np.full(N,a),b)) for k,(a,b) in probe.items()}
    np.savez_compressed(out/"probes.npz",**actions)
    rng=np.random.default_rng([SEED,7121])
    speed=rng.uniform(.36,.78,N)
    goals=speed,rng.uniform(*TARGET_RANGE,N),500.*speed**2/rng.uniform(1.55,6.45,N)
    risk={}
    computed={}
    for k,(a,b) in probe.items():
        key=a,b.tobytes()
        if key not in computed:computed[key]=plan(lib,obs,a,b,goals)
        risk[k]=computed[key]
    commands={k+"_"+t:v for k,(cmd,_) in risk.items() for t,v in cmd.items()}
    np.savez_compressed(out/"decisions.npz",**commands,speed=speed,target=goals[1],line=goals[2])
    truth=w.outcome(EVALUATE,EVALUATE_SPEED)
    result={k:{**grade(w,c,goals),**prediction_loss(f,truth)} for k,(c,f) in risk.items()}
    names=list(result)
    np.savez_compressed(out/"scores.npz",names=names,
        **{j:np.column_stack([d[j] for d in result.values()]) for j in result[names[0]]})
    average={k:{m:float(v.mean()) for m,v in d.items()} for k,d in result.items()}
    diff={}
    for k,v in result.items():
        print(k,PROBES[probe[k][0]],*[int(v[j].sum()) for j in
               ["joint","transport","delivery","line_joint"]],round(average[k]["mae_mm"],4),flush=True)
        if k=="lookahead":continue
        diff[k]={m:paired(result["lookahead"][m],v[m]) for m in
                       ("joint","line_joint","transport","delivery","mae_mm","stable_brier","contrast_mae")}
    results=dict(n=N,means=average,comparison=diff,protocol_sha=file_sha(out/"protocol.json"),
        line_feasible=int(np.sum(500.*goals[0]**2/w.best_safe()<=goals[2])),
        probes={k:np.bincount(c[:,1],minlength=len(PROBES)).tolist() for k,c in actions.items()})
    (out/"results.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("frozen",type=Path)
    q.add_argument("out",type=Path)
    a=q.parse_args()
    run(a.out,a.frozen)
