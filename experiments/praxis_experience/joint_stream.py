"""Collect matched measurements for sequential arm memory without task outcomes."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import json
import os
from pathlib import Path

import numpy as np
from collect_response import sha, reset_branch, snapshot, SETTINGS_SHA
from contact_panel import source_history
from joint_response import require, mechanics, controller

HERE=Path(__file__).resolve().parent
STUDIES={"select":(8,6137204),"test":(27,6137205)}
TICK,WINDOW=21,12
PAIRS,COUNT=2,8
REPS=3


def plan(role):
    """Randomly order two banks of eight within each independent block."""
    blocks,seed=STUDIES[role]
    rr=np.random.default_rng(seed)
    m=np.empty((blocks,PAIRS,COUNT,2,7))
    m[:,:,:,0]=rr.uniform(-.012,.012,(blocks,PAIRS,COUNT,7))
    m[:,:,:,1]=rr.uniform(-.4,.6,(blocks,PAIRS,COUNT,7))
    m[:,:,:2,1]=0.
    m[:,:,2:4,0]=0.
    for group in m.reshape(-1,COUNT,2,7):
        rr.shuffle(group)
    n=blocks*PAIRS*COUNT
    if role=="select":
        earlier=rr.integers(0,120,size=n)
        future=np.empty((n,REPS),int)
        for i in range(n):
            future[i]=rr.choice(16,REPS,replace=False)
    else:
        earlier=np.concatenate([rr.permutation(24) for _ in range(n//24)])
        # Every task has 144 assignments and each layout has 24.
        # The subsequent swaps retain the full-panel distribution.
        shift=rr.permutation(9)
        task_order=np.concatenate([rr.permutation(shift) for _ in range(n*REPS//9)])
        layout=np.empty(len(task_order),int)
        for j in range(9):
            ids=np.flatnonzero(task_order==j)
            layout[ids]=j*6+np.concatenate([rr.permutation(6) for _ in range(len(ids)//6)])
        future=layout.reshape(n,REPS)
        # Require three tasks per arm. Swap only future assignments.
        for i,row in enumerate(future):
            for k in (1,2):
                if row[k]//6 in row[:k]//6:
                    choices=np.flatnonzero((np.isin(future[:,k]//6,row[:k]//6,invert=True)) &
                               (np.sum(future//6==row[k]//6,axis=1)==0))
                    require(len(choices)>0,"No independent replacement task")
                    j=int(rr.choice(choices))
                    future[i,k],future[j,k]=future[j,k],future[i,k]
        require(np.all(np.bincount(future.ravel())==24) and all(len(set(r//6))==REPS for r in future),
                "Task or layout balance failed")
    return m.reshape(n,2,7),earlier,future


def allocate(runs,role):
    source="fit" if role=="select" else "practice"
    target="select" if role=="select" else "test"
    entries=json.loads((runs/"contact-scenes-v1/complete.json").read_text())["rows"]
    motor,earlier,future=plan(role)
    groups=defaultdict(list)
    for bank,kind,which,n in (("write",source,earlier[:,None],120 if role=="select" else 24),
                              ("query",target,future,16 if role=="select" else 54)):
        pool=sorted([e for e in entries if e["role"]==kind],key=lambda e:e["scene"])
        require(len(pool)==n,"The frozen panel changed")
        if kind=="test":
            require(all(len({r["task"] for r in pool[k:k+6]})==1 for k in range(0,54,6)),
                    "Unrecognized grouping by task")
        for (i,j),idx in np.ndenumerate(which):
            e=pool[idx];groups[(bank,e["file"])].append((i,j,e))
    return motor,[(bank,seq[0][2],np.array([(i,j) for i,j,_ in seq],int)) for (bank,_),seq in groups.items()]


def observe(env,base,commands,truth):
    reset_branch(env,base)
    with mechanics(env.arm,truth), controller(env.arm) as rows:
        for u in commands:
            env.step(u[:12],float(u[12]))
    a,b,edit,before,after,_=map(np.stack,zip(*rows,strict=True))
    require(len(a)==WINDOW and not edit.any(),"Incomplete or edited sensing window")
    np.testing.assert_array_equal(a[1:],b[:-1])
    np.testing.assert_array_equal(before[1:],after[:-1])
    return np.vstack((a[:1],b)),np.vstack((before[:1],after))


def worker(job):
    from praxis_sim.config import SimConfig,from_dict
    from praxis_sim.env import SimEnv
    cfg,runs,dest,bank,entry,ids,params=job
    name=entry["file"]
    path=runs/"contact-scenes-v1"/name
    require(sha(path)==entry["sha"],"Original trajectory changed")
    info,u,_,ref=source_history(path)
    require(all(info[k]==entry[k] for k in ("scene","role","task")),"Scene identity changed")
    config=from_dict(SimConfig,cfg)
    config.task.name=info["task"]
    config.scene.assets_dir=os.environ["PRAXIS_SIM_CACHE"]
    spec=config.env_config();spec.render=False
    with SimEnv(spec) as env:
        env.reset(info["scene"])
        for v in u[:TICK]:
            env.step(v[:12],float(v[12]))
        np.testing.assert_array_equal(env.data.qpos,ref[0][TICK])
        np.testing.assert_array_equal(env.data.qvel,ref[1][TICK])
        prefix=snapshot(env)
        plan=u[TICK:TICK+WINDOW]
        cmd,obs=map(np.stack,zip(*(observe(env,prefix,plan,p) for p in params),strict=True))
        np.testing.assert_array_equal(cmd,np.broadcast_to(cmd[0],cmd.shape))
        np.testing.assert_array_equal(obs[:,0],np.broadcast_to(obs[0,0],obs[:,0].shape))
    record=dest/name
    with record.open("xb") as f:
        np.savez_compressed(f,ids=ids,command=cmd[0],observed=obs)
    print(bank,entry["scene"],len(ids),flush=True)
    return dict(bank=bank,file=name,sha=sha(record),source=entry["sha"],scene=info["scene"],
                task=info["task"],count=len(ids))


def run(runs,dest,role,workers):
    require(not os.environ.get("SLURM_JOB_GPUS") and 0<workers<=int(os.environ["SLURM_CPUS_PER_TASK"]),
            "Use CPU workers within allocation")
    settings=runs/"option-b-capture-v2/settings.json"
    require(sha(settings)==SETTINGS_SHA,"Unexpected settings")
    cfg=json.loads(settings.read_text())["config"]
    motor,items=allocate(runs,role)
    jobs=[(cfg,runs,dest,bank,e,ids,motor[ids[:,0]]) for bank,e,ids in items]
    dest.mkdir(exist_ok=False)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=list(pool.map(worker,jobs))
    require(sum(r["count"] for r in rows)==len(motor)*(REPS+1) and
            all(sha(dest/r["file"])==r["sha"] for r in rows),"Incomplete output")
    info=dict(format="joint-stream-v1",role=role,rows=rows,draws=motor.tolist(),settings=SETTINGS_SHA,
              job=os.environ.get("SLURM_JOB_ID"),programs={s:sha(HERE/s) for s in
              ("joint_stream.py","joint_response.py","contact_panel.py","collect_response.py")})
    (dest/"complete.json").write_text(json.dumps(info,sort_keys=True,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("runs","dest"):
        p.add_argument(key,type=Path)
    p.add_argument("--role",choices=STUDIES,required=True)
    p.add_argument("--workers",type=int,required=True)
    run(**vars(p.parse_args()))
