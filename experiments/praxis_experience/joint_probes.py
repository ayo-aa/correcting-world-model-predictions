"""Measure responses to routine and controlled arm movements on previously recorded scenes.

Each response starts from the common tick-21 state. The calibration variables
alter the physical actuator gains only. The learning inputs contain requested
and observed joint positions. The simulator records contact for auditing.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np

from joint_response import controller, mechanics, require, DOF
from collect_response import SETTINGS_SHA, contacts, names_for, reset_branch, sha, snapshot
from contact_panel import source_history
from grip_replay import initial_state
from opening_probe import jobs, TICK, H

PROBES=("ordinary","hold","proximal","distal","sweep","reversals")
COUNTS={"fit":64,"select":16,"practice":24,"test":24}
SEEDS={"fit":87220,"select":87221,"practice":87222,"test":87222}
HERE=Path(__file__).resolve().parent


def machines(role):
    """Independent sets for fitting, selection and transfer. Test and practice share mechanics."""
    n=COUNTS[role]
    rng=np.random.default_rng(SEEDS[role])
    theta=np.zeros((n+1,2,DOF))
    theta[1:,0]=rng.uniform(-.012,.012,(n,DOF))
    theta[1:,1]=rng.uniform(-.40,.60,(n,DOF))
    theta[1:1+n//4,1]=0.
    theta[1+n//4:1+n//2,0]=0.
    return theta


def joint_options(start,lo,hi):
    """Use bounded exploratory motions from the same posture with no access to physics."""
    t=np.arange(1,H+1)/H
    wave=np.sin(t*2*np.pi)[:,None]
    k=np.array([1.,-1.,1.,1.,1.,-1.,1.])
    d=.030*k
    offsets=np.stack((0.*wave*d, wave*d*(np.arange(DOF)<4), wave*d*(np.arange(DOF)>=4),
                      wave*d,np.sin(t*4*np.pi)[:,None]*d))
    return np.clip(start+offsets,lo,hi)


def movements(arm,plan):
    from praxis_sim.robot import site_to_policy,pos_rot_to_pose12
    selected=[plan.copy()]
    raw=joint_options(arm.q_cmd,arm.ik.lo,arm.ik.hi)
    for targets in raw:
        poses=[]
        for q in targets:
            p,r=site_to_policy(*arm.ik.forward(q),arm.frame)
            poses.append(np.r_[pos_rot_to_pose12(p,r),arm.grip_cmd])
        selected.append(np.stack(poses))
    return np.stack(selected)


def emit(env,prefix,u,role,reference=None,subset=None):
    """No task score, physical labels or modified requests enter the returned learning tensors."""
    mats=machines(role) if subset is None else np.asarray(subset,dtype=float)
    reset_branch(env,prefix)
    trajectories=movements(env.arm,u)
    geometry={env.model.geom(name).id:i for i,name in enumerate(names_for(env))}
    pads={int(g):1 if "left" in name else 2 for g,name in env.task._pad_ids.items()}
    values={"joint":[],"observed":[],"pinch":[],"touch":[],"miss":[],"clamp":[]}
    for i,p in enumerate(mats):
        for j,seq in enumerate(trajectories):
            reset_branch(env,prefix)
            np.testing.assert_array_equal(initial_state(env),prefix[0][0])
            points=[]
            touched=[]
            before=env.arm.ik_misses
            with mechanics(env.arm,p),controller(env.arm) as log:
                for t,row in enumerate(seq,TICK+1):
                    obs=env.step(row[:12],float(row[12]))
                    if i==j==0 and reference is not None:
                        np.testing.assert_array_equal(env.data.qpos,reference[0][t])
                        np.testing.assert_array_equal(env.data.qvel,reference[1][t])
                    require(obs.tick==t and env.arm.bad_rows==prefix[0][4],"Time step or arm command mismatch")
                    points.append(env.arm.pinch())
                    touched.append(contacts(env,pads,geometry)[0].any())
            a,b,edit,obs,after,limited=map(np.stack,zip(*log,strict=True))
            require(not edit.any() and len(log)==H,"Expected ordinary requests")
            np.testing.assert_array_equal(b[:-1],a[1:])
            np.testing.assert_array_equal(obs[1:],after[:-1])
            values["joint"].append(np.concatenate((a[:1],b)))
            values["observed"].append(np.concatenate((obs[:1],after)))
            values["pinch"].append(np.stack(points))
            values["touch"].append(touched)
            values["miss"].append(env.arm.ik_misses-before)
            values["clamp"].append(limited)
    out={}
    for k,v in values.items():
        w=np.asarray(v)
        require(np.isfinite(w).all(),"Nonfinite sensor value")
        out[k]=w.reshape(len(mats),len(PROBES),*w.shape[1:])
    np.testing.assert_array_equal(out["joint"],np.broadcast_to(out["joint"][0],out["joint"].shape))
    out["joint"]=out["joint"][0]
    q0=out["observed"][:,:,0]
    np.testing.assert_array_equal(q0,np.broadcast_to(q0[0,0],q0.shape))
    return out


def worker(args):
    from praxis_sim.config import SimConfig,from_dict
    from praxis_sim.env import SimEnv
    cfg,runs,dest,entry=args
    name=entry["file"]
    src=runs/"contact-scenes-v1"/name
    info,u,_,ref=source_history(src)
    require(sha(src)==entry["sha"] and info["scene"]==entry["scene"] and info["role"]==entry["role"],
            "Recorded trajectory does not match the fixed calibration split")
    config=from_dict(SimConfig,cfg)
    config.task.name=info["task"]
    config.scene.assets_dir=os.environ["PRAXIS_SIM_CACHE"]
    spec=config.env_config()
    spec.render=False
    with SimEnv(spec) as env:
        obs=env.reset(info["scene"])
        require(env.prompt==info["prompt"],"Instruction changed")
        for t in range(TICK):
            obs=env.step(u[t,:12],float(u[t,12]))
        require(obs.tick==TICK,"Starting tick changed")
        np.testing.assert_array_equal(env.data.qpos,ref[0][TICK])
        np.testing.assert_array_equal(env.data.qvel,ref[1][TICK])
        data=emit(env,snapshot(env),u[TICK:TICK+H],entry["role"],ref)
    out=dest/name
    item={k:entry[k] for k in ("role","task","scene")}
    with out.open("xb") as f:
        np.savez_compressed(f,source=entry["sha"],**item,**data)
    print(entry["role"],entry["scene"],len(data["observed"]),flush=True)
    return dict(**item,file=name,sha=sha(out),source=entry["sha"],trials=len(data["observed"])*len(PROBES),
                contact=int(data["touch"].any(-1).sum()),miss=int((data["miss"]>0).sum()),
                clamp=int(data["clamp"].any((-1,-2)).sum()))


def programs():
    return {k:sha(HERE/k) for k in ("joint_probes.py","joint_response.py","contact_panel.py",
                  "opening_probe.py","local_branches.py","collect_response.py","contact_scenes.py")}


def run(runs,dest,role,workers):
    require(not os.environ.get("SLURM_JOB_GPUS") and 1<=workers<=int(os.environ["SLURM_CPUS_PER_TASK"]),
            "Expected a CPU task with sufficient worker slots")
    settings=runs/"option-b-capture-v2/settings.json"
    require(sha(settings)==SETTINGS_SHA,"Unrecognized simulator configuration")
    cfg=json.loads(settings.read_text())["config"]
    if role=="test":
        from drive_unseen import jobs as new_jobs
        entries,_=new_jobs(runs)
    else:
        entries,_=jobs(runs,[role])
    require(len(entries)==dict(fit=120,select=16,practice=24,test=54)[role],"Incomplete source assignment")
    dest.mkdir(exist_ok=False)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=list(pool.map(worker,[(cfg,runs,dest,e) for e in entries]))
    require(all(sha(dest/r["file"])==r["sha"] for r in rows),"Output digest mismatch")
    result=dict(role=role,programs=programs(),settings=SETTINGS_SHA,source=sha(runs/"contact-scenes-v1/complete.json"),
                rows=rows,options=PROBES,machines=machines(role).tolist(),N=COUNTS[role]+1,
                job=os.environ.get("SLURM_JOB_ID"),trials=sum(r["trials"] for r in rows))
    (dest/"complete.json").write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("runs","dest"):
        p.add_argument(name,type=Path)
    p.add_argument("--role",choices=COUNTS,required=True)
    p.add_argument("--workers",type=int,default=12)
    run(**vars(p.parse_args()))
