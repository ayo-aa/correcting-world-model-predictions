"""MuJoCo paired potential outcomes in the Praxis Franka environment.

The unknown surface changes sliding friction after the cube first travels
a specified distance. All branches restore a common state. The switch uses
only integrated physics substeps. Query outcomes are reserved for the evaluator.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import mujoco
from nndl_research.environments.transfer import TransferEnv, OutcomeRules
from praxis_sim.scene import TABLE_GEOM


REGIMES={
    "pilot": ((20,45,70,95),(.12,.35,.63)),
    "fit": ((14,37,60,83,106),(.10,.29,.49,.78)),
    "dev": ((24,48,71,97),(.135,.375,.65)),
    "test": ((29,53,76,101),(.125,.415,.7)),
}
# The agent has a routine push, followed by one choice from PROBES.
# The simulator also evaluates a separate menu that the agent has yet to execute.
ROUTINE = ((80,5),)
PROBES = ((100,3),(125,6),(105,4),(82,3),(95,6),(111,5))
QUERY = ((66,5),(73,4),(80,6),(84,4),(90,5),(93,4),(99,5),
         (104,5),(109,4),(115,5),(119,4),(126,5),(120,6))
CASES = {"pilot":(4320,4),"fit":(5000,48),"dev":(6100,16),"test":(7200,48)}
BASE=0.18


def command_grid(env,stroke,duration):
    for i in range(1,22):
        hand=env.staged_pinch.copy()
        hand[:2]+=env.push_direction*(stroke/1000)*min(i/duration,1.)
        hand[2]+=.07*min(max(0,(i-duration)/4),1)
        yield env._row(hand)


def digest(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def trial(env,commands,radius_mm,outer):
    m,d=env.model,env.data
    target,table=env.target_geom,m.geom(TABLE_GEOM).id
    pair=[target,table]
    m.geom_friction[pair,0]=BASE
    env.restore()
    init=env.xyz().copy()
    start=digest(env.snapshot()["state"])
    xdir=env.push_direction
    basis=np.array([xdir,[-xdir[1],xdir[0]]])
    to_local=lambda xyz:1000.*(basis@(xyz[:2]-init[:2]))
    original=env.arm.sample_callback
    changed=None
    contact=False
    foreign=False

    def sample():
        nonlocal changed,contact,foreign
        value=original()
        if changed is None:
            a=env.physics_trace[-1]
            if (a[1]-init[0])**2+(a[2]-init[1])**2 >= (radius_mm*.001)**2:
                changed=d.time
                m.geom_friction[pair,0]=outer
        for c in d.contact:
            g1,g2=c.geom
            if g1==target or g2==target:
                other=g2 if g1==target else g1
                if other in env.robot_geoms:
                    contact=True
                elif other!=table:
                    foreign=True
        return value

    env.arm.sample_callback=sample
    trace=[]
    try:
        for command in commands:
            env.step(command,1.)
            trace.append(np.r_[to_local(env.xyz()),1000*(env.xyz()[2]-init[2]),
                               to_local(env.arm.pinch()),1000*(env.arm.pinch()[2]-init[2])])
        env.finish()
    finally:
        env.arm.sample_callback=original
    history=np.array(env.physics_trace)
    n=int(np.ceil(.25/m.opt.timestep))+1
    tail=(history[-n:,1:3]-init[:2])@basis.T*1000.
    final=to_local(env.xyz())
    assert np.allclose(tail[-1],final,atol=1.e-6)
    # Every point during the hold must fall in the goal, bounds allow fast certified scoring.
    drift=np.linalg.norm(tail-final,axis=1).max()
    fail=[int(bool(v)) for v in (env.audit["off_table"],env.audit["fixture_contact"],foreign,
                                env.arm.ik_misses>env._initial["ik_misses"],not contact)]
    return start,np.array(trace),np.r_[final,drift],fail,changed is not None


def design(split):
    radii,mu=REGIMES[split]
    worlds=[(45.,BASE)]+[(float(d),f) for d in radii for f in mu]
    commands=ROUTINE+PROBES+QUERY
    assert len(commands)==len(set(commands))
    return np.array(worlds),np.array(commands)


def rollout(job):
    seed,split,out=job
    file=out/f"scene_{seed}.npz"
    worlds,moves=design(split)
    env=TransferEnv("push",seed=seed,scene_scheme="source-v1",render=False,
                    rules=OutcomeRules(goal_radius=.012))
    try:
        layout=np.r_[env.xyz(),env.push_direction,env.arm.pinch(),env.data.qpos[:7]]
        controls=[np.array(list(command_grid(env,*m))) for m in moves]
        chunks=[]
        start=None
        for d,mu in worlds:
            group=[]
            for commands in controls:
                root,trace,final,flags,cross=trial(env,commands,d,mu)
                if start is None:
                    start=root
                if root!=start:
                    raise RuntimeError("Simulator did not restore the common initial state")
                group.append((trace,final,flags,cross))
            chunks.append(group)
        traces,finals,flags,cross=[np.asarray([[a[i] for a in group] for group in chunks]) for i in range(4)]
        if not np.isfinite(traces).all() or not np.isfinite(finals).all():
            raise ValueError(f"Nonfinite trajectory in {seed}")
        with file.with_suffix(".partial").open("wb") as stream:
            np.savez_compressed(stream,seed=seed,split=split,worlds=worlds,moves=moves,
                     nr=len(ROUTINE),npb=len(PROBES),layout=layout,start_sha=start,command_sha=digest(controls),
                     traces=traces.astype('f4'),outcomes=finals,flags=flags.astype('u1'),cross=cross,
                     versions=[np.__version__,mujoco.__version__])
        file.with_suffix(".partial").replace(file)
        return seed,flags.sum((0,1)),np.max(finals[:,:,2]),np.ptp(finals[:,:,0],axis=0).max()
    finally:
        env.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=CASES,required=True)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--shard",type=int,default=0)
    p.add_argument("--shards",type=int,default=1)
    args=p.parse_args()
    first,n=CASES[args.split]
    if not 0<=args.shard<args.shards:
        raise ValueError("Invalid shard")
    args.out.mkdir(parents=True,exist_ok=True)
    jobs=[(seed,args.split,args.out) for seed in range(first+args.shard,first+n,args.shards)]
    if any((args.out/f"scene_{seed}.npz").exists() for seed,_,_ in jobs):
        raise ValueError("Choose a new run directory")
    start=time.monotonic()
    print("Config",args.split,first,n,args.shard,args.shards,flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for seed,f,d,x in pool.map(rollout,jobs):
            print("Published",seed,"flags",f,"drift",d,"range",x,"elapsed",round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":
    main()
