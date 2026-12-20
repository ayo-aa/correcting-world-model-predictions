"""Branch from each verified H100 decision and vary only the gripper dynamics.

Each fork starts from the nominal recorded state, even at later decisions.
This tests local counterfactuals. A different experiment evaluates whole tapes.
Motion labels cover matched horizons. Simulator labels are hidden from learners.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import time
import numpy as np

from grip_replay import ALPHA, WORLDS, calibrated, initial_state

HORIZONS=(3,6,12,18)


def snap(env):
    return (initial_state(env),env.tick_count,deepcopy(env.task.status),env.arm.ik_misses,env.arm.bad_rows)


def restore(env,ref):
    import mujoco
    state,tick,task,miss,bad=ref
    d=env.data
    spec=mujoco.mjtState.mjSTATE_INTEGRATION
    end=mujoco.mj_stateSize(env.model,spec)
    mujoco.mj_setState(env.model,d,state[:end],spec)
    env.arm.q_cmd=state[end:-1].copy()
    env.arm.grip_cmd=float(state[-1])
    env.tick_count=tick
    env.task.status=deepcopy(task)
    env.arm.ik_misses=miss
    env.arm.bad_rows=bad
    # mj_step refreshes kinematics on the first physics substep. Avoid
    # adding a forward dynamics pass that could change the warm start.
    np.testing.assert_array_equal(initial_state(env),state)


def panel(folder,out,env,meta,worlds,multipliers,smoke):
    movable=[o for o in meta["object_names"] if o!="board"]
    body=[env.model.body(o).id for o in movable]
    geoms=[env.model.geom(o).id for o in movable]
    pads=sorted(env.task._pad_ids)
    assert len(pads)==4
    assert min(env.model.geom_priority[pads])>max(env.model.geom_priority[geoms])
    base=env.model.geom_friction[pads,0].copy()
    n=worlds.index((1.,1.))
    a=multipliers.index(1.)
    env.reset(meta["scene_seed"])
    assert env.prompt==meta["prompt"]
    w=len(worlds);m=len(multipliers);h=len(HORIZONS)
    counts=0
    records=[]
    for call in range(meta["calls"]):
        with np.load(folder/f"call_{call:03d}.npz",allow_pickle=False) as f:
            k=f["executed_row"]
            np.testing.assert_array_equal(k,np.arange(len(k)))
            q=f["qpos"];v=f["qvel"]
            cmds=f["proposed_pose"][k]
            grip=f["proposed_grip"][k]
            objects=f["object_xyz"][:,:len(body)]
            measured=f["observed_grip"]
            seed=int(f["seed"])
        np.testing.assert_array_equal(q[0],env.data.qpos)
        np.testing.assert_array_equal(v[0],env.data.qvel)
        np.testing.assert_array_equal(objects[0],env.data.xpos[body])
        eligible=len(k)>max(HORIZONS) and (not smoke or call in (0,3,4,5))
        if eligible:
            ref=snap(env)
            position=np.empty((w,m,h,len(body),3))
            sensors=np.empty((w,m,h,4))
            success=np.empty((w,m,h),bool)
            issue=np.empty((w,m,3),bool)
            for i,(pad,gain) in enumerate(worlds):
                for j,alpha in enumerate(multipliers):
                    env.model.geom_friction[pads,0]=base*pad
                    restore(env,ref)
                    requests=calibrated(grip[:max(HORIZONS)],alpha,gain)
                    for t,g in enumerate(requests,1):
                        obs=env.step(cmds[t-1],float(g))
                        assert obs.tick==ref[1]+t
                        if t in HORIZONS:
                            l=HORIZONS.index(t)
                            position[i,j,l]=env.data.xpos[body]
                            sensors[i,j,l]=np.r_[obs.ee_pose[:3],obs.grip]
                            success[i,j,l]=obs.status.success
                        if i==n and j==a:
                            np.testing.assert_array_equal(q[t],env.data.qpos)
                            np.testing.assert_array_equal(v[t],env.data.qvel)
                            np.testing.assert_array_equal(objects[t],env.data.xpos[body])
                            np.testing.assert_allclose(measured[t],obs.grip,atol=1.e-6,rtol=0)
                    issue[i,j]=env.task.status.failed,env.arm.ik_misses>ref[3],env.arm.bad_rows>ref[4]
                    counts+=1
            env.model.geom_friction[pads,0]=base
            restore(env,ref)
            if not np.isfinite(position).all() or not np.isfinite(sensors).all():
                raise ValueError("Nonfinite branch")
            records.append((call,seed,ref[1],hashlib.sha256(ref[0].tobytes()).hexdigest(),
                   position.astype("f4"),sensors.astype("f4"),success,issue))
        # Continue the recorded trajectory once, from the unmodified checkpoint.
        for l,(u,g) in enumerate(zip(cmds,grip,strict=True),1):
            env.step(u,float(g))
            np.testing.assert_array_equal(q[l],env.data.qpos)
            np.testing.assert_array_equal(v[l],env.data.qvel)
        if smoke and call==5:break
    if not smoke:
        assert env.tick_count==meta["ticks"]
        assert bool(env.summary()["success"])==bool(meta["simulator"]["success"])
    names=("call","sampler","tick","start_sha","positions","sensor","success","flags")
    table={k:np.stack(v) for k,v in zip(names,zip(*records))}
    with out.with_suffix(".partial").open("wb") as f:
        np.savez_compressed(f,**table,task=meta["task"],scene=meta["scene_seed"],
             split=meta["split"],horizons=HORIZONS,worlds=worlds,multipliers=multipliers,
             objects=movable,code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             source_job=meta["job_id"],nominal_bitwise=True)
    out.with_suffix(".partial").replace(out)
    return counts,len(records),int(table["flags"].sum())


def run(job):
    from praxis_sim.config import SimConfig,from_dict
    from praxis_sim.env import SimEnv
    folder,cfg,dest,smoke=job
    if shutil.disk_usage(dest).free<2*1024**3:
        raise OSError("Insufficient storage")
    meta=json.loads((folder/"summary.json").read_text())
    c=from_dict(SimConfig,cfg)
    c.task.name=meta["task"]
    c.scene.assets_dir=os.environ["PRAXIS_SIM_CACHE"]
    params=c.env_config()
    params.render=False
    start=time.monotonic()
    worlds=[(1.,1.),(.5,.8),(1.25,1.12)] if smoke else WORLDS
    multipliers=[1.,.8,1.25] if smoke else ALPHA
    with SimEnv(params) as env:
        result=panel(folder,dest/(folder.name+".npz"),env,meta,worlds,multipliers,smoke)
    return folder.name,*result,round(time.monotonic()-start,2)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    meta=json.loads((args.source/"settings.json").read_text())
    paths=[args.source/f"{c['task']}-{c['seed']}" for c in meta["cases"]]
    assert len(set(paths))==88
    args.dest.mkdir(exist_ok=True,parents=True)
    if args.smoke:paths=paths[:2]
    jobs=[(s,meta["config"],args.dest,args.smoke) for s in paths if not (args.dest/(s.name+".npz")).exists()]
    print("Processing",len(jobs),"tapes",args.workers,"workers",flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,row in enumerate(pool.map(run,jobs)):
            print(i+1,*row,flush=True)
    print("Finished",len(jobs),"tapes",flush=True)


if __name__=="__main__":
    main()
