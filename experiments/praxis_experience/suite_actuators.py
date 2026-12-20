"""Characterize the gripper intervention across all 18 Runway task definitions.

Obtain a fixed command tape from the vendor's privileged scripted demonstrator.
Every branch begins at the identical reset, and every branch runs the full
native time limit. No Praxis checkpoint participates in the scripted trials.
"""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import time
import numpy as np

from grip_replay import calibrated, initial_state, TRANSFER, ALPHA

SCENES=tuple(range(9200,9216))
PILOT=9180
CASES=[(1.,1.)]+TRANSFER
LABELS=("hit","hit_at","off_table","ik_miss","invalid","ticks","max_grip")


def tasks():
    from praxis_sim.eval_suites import DROID_TASKS,HARD_TASKS
    names=tuple(DROID_TASKS+HARD_TASKS)
    assert len(set(names))==len(names)==18
    return names


def nominal(env,seed,options):
    from praxis_sim import pose
    from praxis_sim.scripted import ScriptedPick,ScriptedConfig
    policy=ScriptedPick(ScriptedConfig(**options))
    obs=env.reset(seed)
    start=initial_state(env)
    policy.reset(env)
    pos=[];grip=[];trace=[]
    while env.tick_count<env.max_ticks:
        cmds=policy.step(obs)
        poses,grips=pose.wire_to_arrays(cmds)
        for q,g in zip(poses,grips,strict=True):
            obs=env.step(q,float(g))
            pos.append(q);grip.append(g)
            trace.append(initial_state(env))
            if env.tick_count>=env.max_ticks:break
    raw=np.column_stack([pos,grip])
    assert np.isfinite(raw).all() and len(raw)==env.max_ticks
    return start,raw,np.array(trace),env.summary()


def one(job):
    from praxis_sim.config import from_dict,SimConfig
    from praxis_sim.env import SimEnv
    name,seed,cfg,dest,smoke=job
    t0=time.monotonic()
    c=from_dict(SimConfig,cfg)
    c.task.name=name
    c.scene.assets_dir=os.environ["PRAXIS_SIM_CACHE"]
    config=c.env_config()
    config.render=False
    with SimEnv(config) as env:
        start,raw,trace,base=nominal(env,seed,cfg["policy"]["scripted"])
        pads=sorted(env.task._pad_ids)
        assert len(pads)==4
        mu=env.model.geom_friction[pads,0].copy()
        u=raw[:,-1]
        regimes=CASES if not smoke else [CASES[0],CASES[1]]
        candidates=ALPHA if not smoke else (1.,1.10)
        records=np.zeros((len(regimes),len(candidates),len(LABELS)))
        signals=np.zeros((len(regimes),len(candidates),len(u)),"f4")
        verified=False
        for w,(friction,gain) in enumerate(regimes):
            for i,alpha in enumerate(candidates):
                env.model.geom_friction[pads,0]=mu
                env.reset(seed)
                np.testing.assert_array_equal(initial_state(env),start)
                env.model.geom_friction[pads,0]=mu*friction
                exact=w==0 and alpha==1.
                action=calibrated(u,alpha,gain)
                for k,(q,g) in enumerate(zip(raw[:,:12],action,strict=True)):
                    obs=env.step(q,float(g))
                    signals[w,i,k]=obs.grip
                    if exact:
                        np.testing.assert_array_equal(initial_state(env),trace[k])
                r=env.summary()
                assert int(r["ticks"])==len(u)
                if exact:
                    assert r["success"]==base["success"] and r["success_tick"]==base["success_tick"]
                    verified=True
                records[w,i]=[r["success"],r["success_tick"] or -1,r["object_off_table"],
                       r["ik_misses"],r["bad_rows"],r["ticks"],signals[w,i].max()]
        assert verified and np.isfinite(records).all() and np.isfinite(signals).all()
        file=dest/f"{name}-{seed}.npz"
        if file.exists():raise FileExistsError(file)
        if shutil.disk_usage(dest).free<2*1024**3:
            raise OSError("Shared storage reserve")
        with file.with_suffix(".partial").open("wb") as f:
            np.savez_compressed(f,seed=seed,task=name,verified=verified,mechanism=regimes,
                multipliers=candidates,metrics=records,fields=LABELS,gripper=signals,request=u,
                command_digest=hashlib.sha256(raw.tobytes()).hexdigest(),
                code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                first_state=hashlib.sha256(start.tobytes()).hexdigest(),source="ScriptedPick")
        file.with_suffix(".partial").replace(file)
        return name,seed,len(u),int(base["success"]),int(records[:,:,0].sum()),round(time.monotonic()-t0,2)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("settings",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--start",type=int,default=0)
    p.add_argument("--stride",type=int,default=1)
    a=p.parse_args()
    conf=json.loads(a.settings.read_text())["config"]
    a.out.mkdir(exist_ok=True,parents=True)
    seeds=(PILOT,) if a.smoke else SCENES
    assert 0<=a.start<a.stride
    jobs=[(t,s,conf,a.out,a.smoke) for s in seeds for t in tasks()]
    todo=[j for j in jobs[a.start::a.stride] if not (a.out/f"{j[0]}-{j[1]}.npz").exists()]
    print("Running",len(todo),"scripted tapes",flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for i,row in enumerate(pool.map(one,todo)):
            print(i+1,*row,flush=True)
    print("Finished",len(todo),"scripted tapes",flush=True)


if __name__=="__main__":
    main()
