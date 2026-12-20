"""Replay frozen H100 command sequences under unseen changes to the gripper.

Each condition has a pad friction multiplier and a grip response multiplier.
In every rollout a fixed scalar acts on all future grip proposals. The original
arm commands are unchanged. The simulator is reset from scratch each time.
We record the full available trajectory even if the success event occurs early.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil
import time
import numpy as np

# First nine conditions are for fitting calibration methods on training scenes.
# The final four are interpolation tests, held back until the method is fixed.
FIT=list(itertools.product((.50,1.,1.50),(.80,1.,1.20)))
TRANSFER=list(itertools.product((.65,1.25),(.88,1.12)))
WORLDS=FIT+TRANSFER
ALPHA=(.80,.90,1.,1.10,1.25)
NOMINAL=WORLDS.index((1.,1.))
UNCHANGED=ALPHA.index(1.)
MEASURES=("hit_tick","live_at_end","held_after_15","off_table","ik_miss","bad_row",
          "max_height_gain_mm","pad_contact_ticks","effective_friction_checks")


def tape(folder):
    meta=json.loads((folder/"summary.json").read_text())
    pose=[];grip=[];q=[];v=[];calls=[]
    for i in range(meta["calls"]):
        with np.load(folder/f"call_{i:03d}.npz",allow_pickle=False) as f:
            rows=f["executed_row"]
            np.testing.assert_array_equal(rows,np.arange(len(rows)))
            pose.append(f["proposed_pose"][rows])
            grip.append(f["proposed_grip"][rows])
            np.testing.assert_array_equal(f["applied_grip"],grip[-1].clip(0,1))
            calls.append(len(rows))
            q.append(f["qpos"][1:]);v.append(f["qvel"][1:])
    assert sum(calls)==meta["ticks"]
    return (meta,*map(np.concatenate,(pose,grip,q,v)),np.array(calls))


def calibrated(request,alpha,gain):
    """Respect clipped actuator limits before and after the response change."""
    return np.clip(np.clip(request.astype(float)*alpha,0.,1.)*gain,0.,1.)


def initial_state(env):
    import mujoco
    spec=mujoco.mjtState.mjSTATE_INTEGRATION
    state=np.empty(mujoco.mj_stateSize(env.model,spec))
    mujoco.mj_getState(env.model,env.data,state,spec)
    return np.r_[state,env.arm.q_cmd,env.arm.grip_cmd]


def simulate(env,meta,pose,grip,ref_q,ref_v,worlds,actions,exact=True):
    names=meta["object_names"]
    ids=[env.model.body(n).id for n in names if n!="board"]
    geoms={env.model.geom(n).id for n in names if n!="board"}
    pads=sorted(env.task._pad_ids)
    assert len(pads)==4
    nominal=env.model.geom_friction[pads,0].copy()
    assert min(env.model.geom_priority[pads])>max(env.model.geom_priority[list(geoms)])
    condition0=worlds.index((1.,1.))
    default=actions.index(1.)
    n=len(pose)
    results=np.full((len(worlds),len(actions),len(MEASURES)),np.nan)
    # Only uncorrected traces supply a source history.
    sensor=np.empty((len(worlds),n+1,4),"f4")
    obj=np.empty((len(worlds),n+1,len(ids),3),"f4")
    touched=np.zeros((len(worlds),n+1),bool)
    first=None
    worst=0.
    trace_count=0
    try:
        for i,(friction,gain) in enumerate(worlds):
            for j,alpha in enumerate(actions):
                env.model.geom_friction[pads,0]=nominal
                obs=env.reset(meta["scene_seed"])
                start=initial_state(env)
                if first is None:
                    first=start
                np.testing.assert_array_equal(start,first)
                assert env.prompt==meta["prompt"]
                env.model.geom_friction[pads,0]=nominal*friction
                z0=env.data.xpos[ids,2].copy()
                if j==default:
                    sensor[i,0]=np.r_[obs.ee_pose[:3],obs.grip]
                    obj[i,0]=env.data.xpos[ids]
                recorded=i==condition0 and j==default
                commands=calibrated(grip,alpha,gain)
                hit=-1;held=-1;contact_ticks=0;checked=0;rise=0.
                for k,(row,value) in enumerate(zip(pose,commands,strict=True),1):
                    obs=env.step(row,float(value))
                    assert obs.tick==k
                    if recorded:
                        worst=max(worst,float(np.max(np.abs(ref_q[k-1]-env.data.qpos))),
                                  float(np.max(np.abs(ref_v[k-1]-env.data.qvel))))
                    if j==default:
                        sensor[i,k,:3]=obs.ee_pose[:3]
                        sensor[i,k,-1]=obs.grip
                        obj[i,k]=env.data.xpos[ids]
                    if obs.status.success and hit<0:
                        hit=k
                    if hit>0 and k==hit+15:
                        held=int(obs.status.success)
                    rise=max(rise,float(np.max(env.data.xpos[ids,2]-z0)))
                    if j==default:
                        for contact in env.data.contact:
                            a,b=map(int,contact.geom)
                            if b in pads:a,b=b,a
                            if a in pads and b in geoms:
                                expected=env.model.geom_friction[a,0]
                                if abs(contact.friction[0]-expected)>1.e-7:
                                    raise ValueError("The effective pad friction differs from the intervention")
                                touched[i,k]=True
                                checked+=1
                        contact_ticks+=int(touched[i,k])
                if not np.isfinite(initial_state(env)).all():
                    raise ValueError("Nonfinite simulator state")
                r=env.summary()
                if recorded and exact:
                    if (worst!=0 or bool(r["success"])!=bool(meta["simulator"]["success"])
                        or (None if hit<0 else hit)!=meta["success_tick"]):
                        raise RuntimeError(f"Baseline replay mismatch {meta['scene_seed']} {worst} {hit}")
                results[i,j]=[hit,int(r["success"]),held,int(r["object_off_table"]),
                              r["ik_misses"],r["bad_rows"],rise*1000.,
                              contact_ticks if j==default else -1,checked if j==default else -1]
                trace_count+=1
    finally:
        env.model.geom_friction[pads,0]=nominal
    for a in (results,sensor,obj):
        if not np.isfinite(a).all():raise RuntimeError("Invalid records")
    assert len(worlds)*len(actions)==trace_count
    return dict(results=results,sensor=sensor,object_xyz=obj,touched=touched,
                start_hash=hashlib.sha256(first.tobytes()).hexdigest(),
                max_state_error=worst,nominal_pad=nominal)


def run(job):
    from praxis_sim.config import SimConfig,from_dict
    from praxis_sim.env import SimEnv
    f,output,cfg,worlds,actions=job
    dest=output/(f.name+".npz")
    if dest.exists():raise ValueError("Duplicate result")
    t=time.monotonic()
    if shutil.disk_usage(output).free<2*1024**3:
        raise OSError("Project storage below 2 GiB")
    meta,pose,grip,q,v,calls=tape(f)
    config=from_dict(SimConfig,cfg)
    config.task.name=meta["task"]
    config.scene.assets_dir=os.environ["PRAXIS_SIM_CACHE"]
    params=config.env_config()
    params.render=False
    with SimEnv(params) as env:
        rows=simulate(env,meta,pose,grip,q,v,worlds,actions)
    with dest.with_suffix(".partial").open("wb") as stream:
        np.savez_compressed(stream,**rows,worlds=worlds,alpha=actions,measures=MEASURES,
               task=meta["task"],seed=meta["scene_seed"],calls=calls,
               pose=pose,request=grip,split=meta["split"],source_job=meta["job_id"],
               object_names=[n for n in meta["object_names"] if n!="board"])
    dest.with_suffix(".partial").replace(dest)
    return f.name,float(time.monotonic()-t),rows["max_state_error"],int(rows["touched"].sum())


def main():
    import mujoco
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--start",type=int,default=0)
    p.add_argument("--stride",type=int,default=1)
    a=p.parse_args()
    manifest=json.loads((a.source/"settings.json").read_text())
    a.output.mkdir(parents=True,exist_ok=True)
    tasks=[a.source/(c["task"]+"-"+str(c["seed"])) for c in manifest["cases"]]
    assert len(set(tasks))==88 and 0<=a.start<a.stride
    worlds=WORLDS
    actions=ALPHA
    if a.smoke:
        tasks=tasks[:2]
        worlds=[(1.,1.),(.5,.8),(1.25,1.12)]
        actions=(.8,1.,1.25)
    jobs=[(path,a.output,manifest["config"],worlds,actions)
          for path in tasks[a.start::a.stride] if not (a.output/(path.name+".npz")).exists()]
    print("Replay",len(jobs),"sequences",len(worlds)*len(actions),"branches per sequence",
          "versions",np.__version__,mujoco.__version__,"workers",a.workers,flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for i,(name,wall,error,touched) in enumerate(pool.map(run,jobs)):
            print(i+1,name,"elapsed",round(wall,2),"drift",error,"contact ticks",touched,flush=True)
    print("Finished",len(jobs),"tapes",flush=True)


if __name__=="__main__":
    main()
