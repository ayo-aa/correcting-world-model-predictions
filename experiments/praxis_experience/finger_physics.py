"""Count contacts at physics frequency over each existing small-grip pair.

Keep the control loop unchanged. Record the preexisting kinematics and
contacts after each original mj_step. Require exact agreement when sampled at
the control frequency, including sensor, object, status and pad fields.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import shutil
import time
from unittest.mock import patch
import numpy as np

from arm_branches import verify_frame
from contact_sweep import contact
import gentle_motion as small
from local_branches import snap,restore
from partial_execution import CUT,END,H,bodies,sha,SETTINGS_SHA,split

ACTIONS=np.arange(7,19)
N=34
TASKS=("peg_in_hole_6mm","stack_three_blocks")


def freeze(folder):
    folder.mkdir(exist_ok=True,parents=True)
    ref,_=small.freeze(folder/"original")
    spec=dict(ref=ref,code=sha(__file__),substeps=N,horizon=H,actions=ACTIONS.tolist(),
        frequency="Record the state and contact codes following each physics step at 510 Hz.",
        scope="Retain all six small grip pairs from each of the 24 source pilot and evaluation episodes.",
        check="The low-frequency samples must match all recorded object positions, pad indicators, "
              "finger and wrist readings, events, and original states. Use the records only for scoring.")
    body=json.dumps(spec,sort_keys=True,indent=2)+"\n"
    p=folder/"physics.json"
    if not p.exists():
        p.write_text(body)
    if p.read_text()!=body:
        raise ValueError("Different substep recording")
    return sha(p),ref


def record(env,tape,trial):
    import mujoco
    info=json.loads(str(tape["info"]))
    task,scene=info["task"],info["scene"]
    if (info["split"] not in ("pilot","eval") or task not in TASKS or not trial["verified"]
        or not info["passed"] or info["maximum_error"]!=0. or info["digest"]!=str(tape["original_sha"])
        or task!=str(trial["task"]) or scene!=int(trial["scene"])):
        raise ValueError("Only verified pilot and evaluation recordings")
    env.reset(scene)
    eq=np.testing.assert_array_equal
    names,ids,lookup=bodies(env)
    eq(names,trial["objects"])
    eq(trial["cell"],0)
    eq(trial["call"],np.flatnonzero(tape["length"]>=END))
    eq(trial["tick"],tape["start"][trial["call"]]+CUT)
    if env.prompt!=str(tape["prompt"]) or env.arm.substeps!=N:
        raise ValueError("Changed instruction or control frequency")
    np.testing.assert_allclose(env.model.opt.timestep*N*15,1.,atol=1.e-12,rtol=0.)
    n=len(trial["call"])
    shape=(n,len(ACTIONS),H*N+1)
    pads=np.zeros(shape+(len(ids),),np.uint8)
    xyz=np.empty(shape+(len(ids),3))
    pinch=np.empty(shape+(3,))
    def advance(t):
        env.step(tape["pose"][t],float(tape["grip"][t]))
        verify_frame(env,tape,t+1,ids)
    verify_frame(env,tape,0,ids)
    step=mujoco.mj_step
    def sample(m,d):
        nonlocal sub
        step(m,d)
        sub+=1
        xyz[i,col,sub]=d.xpos[ids]
        pinch[i,col,sub]=env.arm.pinch()
        pads[i,col,sub]=contact(d,lookup)
    i=0
    for start,length in zip(tape["start"],tape["length"],strict=True):
        assert env.tick_count==start
        cut=start+CUT
        if length>=END:
            for t in range(start,cut):
                advance(t)
            snapshot=snap(env)
            assert split.digest(snapshot[0])==trial["initial"][i]
            xyz[i,:,0]=env.data.xpos[ids]
            pinch[i,:,0]=env.arm.pinch()
            pads[i,:,0]=contact(env.data,lookup)
            cmd=np.column_stack((tape["pose"][cut:cut+H],tape["grip"][cut:cut+H]))
            pose,finger=small.schedule(cmd)
            eq(pose[7:13],pose[13:19])
            for col,a in enumerate(ACTIONS):
                restore(env,snapshot)
                sub=0
                with patch.object(mujoco,"mj_step",sample):
                    for k in range(H):
                        obs=env.step(pose[a,k],float(finger[a,k]))
                        assert sub==N*(k+1)
                        eq(obs.ee_pose[:3],trial["outcome"][i,a,k,:3])
                        eq(obs.grip,trial["outcome"][i,a,k,3])
                        eq([obs.status.failed,obs.status.success,env.arm.ik_misses>snapshot[3],
                            env.arm.bad_rows>snapshot[4]],trial["events"][i,a,k+1])
                eq(xyz[i,col,::N],trial["positions"][i,a])
                eq(pads[i,col,::N],trial["contacts"][i,a])
            restore(env,snapshot)
            i+=1
        for t in range(cut if length>=END else start,start+length):
            advance(t)
    assert i==n and env.tick_count==info["ticks"] and env.summary()["success"]==info["success"]
    if not np.isfinite(xyz).all() or not np.isfinite(pinch).all():
        raise ValueError("Missing recording")
    return dict(task=task,scene=scene,call=trial["call"],tick=trial["tick"],objects=names,
                actions=ACTIONS,position=xyz,pinch=pinch,contact=pads,substeps=N)


def worker(job):
    from praxis_sim.config import SimConfig,from_dict
    from praxis_sim.env import SimEnv
    task,scene,cfg,root,folder,spec,base=job
    name=f"{task}-{scene}.npz"
    tape=root/"runs/experience-tapes-v1"/name
    trial=root/"runs/experience-small-v1/archive"/name
    dest=folder/name
    digest=sha(trial)
    if dest.exists():
        with np.load(dest,allow_pickle=False) as f:
            if str(f["spec"])!=spec or str(f["source"])!=digest or str(f["tape"])!=sha(tape):
                raise ValueError("Unmatched sources")
        return name,"verified"
    if shutil.disk_usage(folder).free<8*1024**3:
        raise OSError("Check shared storage")
    t=time.monotonic()
    with np.load(tape,allow_pickle=False) as a,np.load(trial,allow_pickle=False) as b:
        recorded,reference_rows=dict(a),dict(b)
    if str(reference_rows["source"])!=sha(tape) or str(reference_rows["protocol"])!=base:
        raise ValueError("Reference changed")
    config=from_dict(SimConfig,cfg)
    config.task.name=task
    config.scene.assets_dir=os.environ["PRAXIS_SIM_CACHE"]
    options=config.env_config()
    options.render=False
    with SimEnv(options) as env:
        data=record(env,recorded,reference_rows)
    tmp=dest.with_suffix("."+os.getenv("SLURM_JOB_ID","local")+".partial")
    with tmp.open("xb") as f:
        np.savez_compressed(f,**data,spec=spec,source=digest,tape=sha(tape),job=os.getenv("SLURM_JOB_ID","local"))
    if dest.exists():
        raise FileExistsError(dest)
    tmp.replace(dest)
    return name,len(data["call"]),round(time.monotonic()-t,2)


def run(root,folder,workers):
    cfg=root/"runs/option-b-capture-v2/settings.json"
    if sha(cfg)!=SETTINGS_SHA or os.environ.get("SLURM_JOB_GPUS"):
        raise ValueError("Use the original simulation settings on CPU")
    if not 0<workers<=int(os.environ["SLURM_CPUS_PER_TASK"]):
        raise ValueError("Check available CPU allocation")
    spec,base=freeze(folder)
    config=json.loads(cfg.read_text())["config"]
    jobs=[]
    for p in sorted((root/"runs/experience-small-v1/archive").glob("*.npz")):
        task,scene=p.stem.split("-")
        jobs.append((task,int(scene),config,root,folder,spec,base))
    if len(jobs)!=24 or set(t[0] for t in jobs)!=set(TASKS):
        raise ValueError("Incomplete source recording")
    print("Substep recording",spec,flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,res in enumerate(pool.map(worker,jobs),1):
            print(i,*res,flush=True)
    print("Verified",len(jobs),"episodes",flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("folder",type=Path)
    ap.add_argument("--workers",type=int,default=4)
    args=ap.parse_args()
    run(args.root,args.folder,args.workers)
