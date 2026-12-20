"""Measure genuinely unexecuted commands on fresh layouts in the Franka simulator.

Study order: collect calibration choices without goals, save predictions, draw two
new target distances, freeze proposed movements, then run all outcome branches.
Physics settings are read by the simulator only. The prediction process receives
a separate file containing just geometry and calibration results.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import numpy as np

from surface import BASE,PROBES,QUERY,ROUTINE,TransferEnv,OutcomeRules,command_grid,digest,trial

# Seed 7406 fails the existing arm staging check before the first interaction.
# Keep the first 64 eligible layouts, including the next consecutive seed.
LAYOUTS=tuple(s for s in range(7400,7465) if s!=7406)
WORLDS=6
CALIBRATION=ROUTINE+PROBES
RADIUS_MM=8.


def environment(seed):
    return TransferEnv("push",seed=seed,scene_scheme="source-v1",render=False,
                        rules=OutcomeRules(goal_radius=.012))


def conditions(seed):
    r=np.random.default_rng([890459,seed])
    # Stratify the transition distance. The outer friction is independent.
    radius=18.+89.*(np.arange(WORLDS-1)+r.random(WORLDS-1))/(WORLDS-1)
    friction=r.uniform(.10,.80,size=WORLDS-1)
    regimes=np.vstack([[45.,BASE],np.column_stack([radius,friction])])
    return regimes[r.permutation(WORLDS)]


def physics(env,action,condition):
    stroke,duration=action
    if duration!=int(duration) or not 3<=int(duration)<=6 or not 66<=stroke<=126:
        raise ValueError(f"Inadmissible command {action}")
    controls=np.array(list(command_grid(env,float(stroke),int(duration))))
    state,trace,final,fail,crossed=trial(env,controls,*condition)
    if not (np.isfinite(trace).all() and np.isfinite(final).all()):
        raise ValueError("Nonfinite rollout")
    return state,digest(controls),trace,final,fail,crossed


def publish(dest,**kwargs):
    with dest.with_suffix(".partial").open("wb") as f:
        np.savez_compressed(f,**kwargs)
    dest.with_suffix(".partial").replace(dest)


def collect(seed,root):
    env=environment(seed)
    try:
        layout=np.r_[env.xyz(),env.push_direction,env.arm.pinch(),env.data.qpos[:7]]
        episodes=[]
        for condition in conditions(seed):
            episodes.append([physics(env,a,condition) for a in CALIBRATION])
        hashes,commands,traces,finals,flags,cross=(
            np.array([[r[i] for r in group] for group in episodes]) for i in range(6))
        if len(np.unique(hashes))!=1:raise ValueError("Initial states differ")
        assert all(np.array_equal(commands[0],u) for u in commands)
        publish(root/"physics"/f"{seed}.npz",worlds=conditions(seed),flags=flags,
               crossings=cross,start_sha=hashes[0,0],command_hashes=commands[0])
        publish(root/"support"/f"{seed}.npz",layout=layout,moves=CALIBRATION,
               traces=traces.astype("f4"),endpoints=finals[:,:,:2])
        return seed,len(CALIBRATION)*WORLDS
    finally:
        env.close()


def execution(seed,root):
    with np.load(root/"physics"/f"{seed}.npz") as f:
        reference=str(f["start_sha"])
        np.testing.assert_array_equal(conditions(seed),f["worlds"])
    decision=root/"decisions.npz"
    with np.load(decision) as f:
        rows=np.flatnonzero(f["layout"]==seed)
        assert len(rows)==WORLDS
        actions=f["actions"][rows]
        names=f["methods"].tolist()
    env=environment(seed)
    try:
        measured=np.empty((WORLDS,len(names),2,3))
        problems=np.empty((WORLDS,len(names),2,5),bool)
        original=np.empty((WORLDS,len(QUERY),3))
        original_flags=np.empty((WORLDS,len(QUERY),5),bool)
        total=0
        for w,condition in enumerate(conditions(seed)):
            cache={}
            def result(action):
                k=tuple(action)
                if k not in cache:
                    state,sha,_,outcome,fail,_=physics(env,k,condition)
                    if state!=reference:raise ValueError("Calibration state mismatch")
                    cache[k]=(outcome,np.array(fail),sha)
                return cache[k][:2]
            for m in range(len(names)):
                for g in range(2):
                    measured[w,m,g],problems[w,m,g]=result(actions[w,m,g])
            for k,a in enumerate(QUERY):
                original[w,k],original_flags[w,k]=result(a)
            total+=len(cache)
        publish(root/"outcomes"/f"{seed}.npz",methods=names,measured=measured,
               flags=problems,original=original,original_flags=original_flags,
               decision_sha=hashlib.sha256(decision.read_bytes()).hexdigest(),trials=total)
        return seed,total
    finally:
        env.close()


def step(job):
    seed,root,mode=job
    return (collect if mode=="collect" else execution)(seed,root)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["collect","execute"])
    parser.add_argument("root",type=Path)
    parser.add_argument("--workers",type=int,default=3)
    args=parser.parse_args()
    folder=args.root/("support" if args.mode=="collect" else "outcomes")
    folder.mkdir(exist_ok=True,parents=True)
    (args.root/"physics").mkdir(exist_ok=True)
    if args.mode=="execute":
        expected=(args.root/"decision.sha256").read_text().strip()
        assert hashlib.sha256((args.root/"decisions.npz").read_bytes()).hexdigest()==expected
    jobs=[(s,args.root,args.mode) for s in LAYOUTS if not (folder/f"{s}.npz").exists()]
    print("Starting",args.mode,len(jobs),flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,(seed,m) in enumerate(pool.map(step,jobs)):
            print(i+1,seed,"unique trials",m,flush=True)


if __name__=="__main__":
    main()
