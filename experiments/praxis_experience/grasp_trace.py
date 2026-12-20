"""Recover the finger feedback from each step of previously measured training actions.

The original spectrum experiment already fixed all ten trajectories and
measured both camera endpoints. Replay those exact movements without rendering.
Retain every finger reading and verify the original state at every step.
Contact and position are separate evaluator fields.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import shutil
import time
import numpy as np

from arm_branches import verify_frame
from contact_sweep import contact
from local_branches import snap,restore
from partial_execution import CUT,END,H,bodies,sha,SETTINGS_SHA
import spectrum_capture as reference


def freeze(folder):
    folder.mkdir(exist_ok=True,parents=True)
    base,_=reference.plan(folder/"original")
    info=dict(spectrum=base,code=sha(__file__),steps=H,cut=CUT,modes=reference.MODES,
              collection="Read the recorded command stream. Check the corresponding sensor endpoint, "
                         "object positions and event flags. Replay the original path exactly.",
              support="Use only the 64 training episodes, one selected command trajectory per state.",
              learning="All twelve measured closure readings for the executed movement.",
              evaluation="Contact indicators and displacement trajectories stay separate from inputs.")
    path=folder/"grip.json"
    s=json.dumps(info,indent=2,sort_keys=True)+"\n"
    if not path.exists():
        path.write_text(s)
    if path.read_text()!=s:
        raise ValueError("Different capture design")
    return sha(path),base


def record(env,tape,trial):
    info=json.loads(str(tape["info"]))
    task,scene=info["task"],info["scene"]
    if (info["split"]!="train" or task not in reference.TASKS or not 2100<=scene<=2131
        or not info["passed"] or info["maximum_error"]!=0. or task!=str(trial["task"])
        or scene!=int(trial["scene"]) or info["digest"]!=str(tape["original_sha"])):
        raise ValueError("Require an audited training recording")
    env.reset(scene)
    if env.prompt!=str(tape["prompt"]):
        raise ValueError("Different initial instruction")
    names,ids,lookup=bodies(env)
    eq=np.testing.assert_array_equal
    eq(names,trial["objects"])
    eq(trial["modes"],reference.MODES)
    eq(trial["call"],np.flatnonzero(tape["length"]>=END))
    eq(trial["tick"],tape["start"][trial["call"]]+CUT)
    n,m,o=len(trial["call"]),len(reference.MODES),len(ids)
    pads=np.zeros((n,m,H+1,o),np.uint8)
    wrist=np.zeros((n,m,H,8))
    xyz=np.zeros((n,m,H+1,o,3))
    def advance(t):
        obs=env.step(tape["pose"][t],float(tape["grip"][t]))
        verify_frame(env,tape,t+1,ids)
        return obs
    verify_frame(env,tape,0,ids)
    i=0
    for k,(start,length) in enumerate(zip(tape["start"],tape["length"],strict=True)):
        assert env.tick_count==start
        if length<END:
            for t in range(start,start+length):
                advance(t)
            continue
        for t in range(start,start+CUT):
            prefix=advance(t)
        eq(np.r_[prefix.ee_pose.astype(float),np.float64(prefix.grip)],trial["sensor"][i,0])
        eq(env.data.xpos[ids],trial["actual"][i,0])
        sl=slice(start+CUT,start+END)
        cmd=np.column_stack((tape["pose"][sl],tape["grip"][sl]))
        a,g,parameters=reference.schedule(cmd,task,scene,k)
        eq(a,trial["arm"][i])
        eq(g,trial["grip"][i])
        eq(parameters,trial["design"][i])
        state=snap(env)
        pads[i,:,0]=contact(env.data,lookup)
        xyz[i,:,0]=env.data.xpos[ids]
        for j in (*range(1,m),0):
            restore(env,state)
            flags=np.zeros(4,bool)
            for u in range(H):
                obs=env.step(a[j,u],float(g[j,u]))
                wrist[i,j,u]=np.r_[obs.ee_pose.astype(float),np.float64(obs.grip)]
                pads[i,j,u+1]=contact(env.data,lookup)
                xyz[i,j,u+1]=env.data.xpos[ids]
                flags|=np.array([obs.status.failed,obs.status.success,env.arm.ik_misses>state[3],
                                  env.arm.bad_rows>state[4]])
                if j==0:
                    verify_frame(env,tape,start+CUT+u+1,ids)
            eq(wrist[i,j,-1],trial["sensor"][i,j+1])
            eq(xyz[i,j,-1],trial["actual"][i,j+1])
            eq(flags,trial["flags"][i,j])
        for t in range(start+END,start+length):
            advance(t)
        i+=1
    assert i==n and env.tick_count==info["ticks"] and env.summary()["success"]==info["success"]
    return dict(hand=wrist,contact=pads,position=xyz,task=task,scene=scene,
                call=trial["call"],tick=trial["tick"],objects=names)


def worker(job):
    from praxis_sim.config import SimConfig,from_dict
    from praxis_sim.env import SimEnv
    task,scene,cfg,root,folder,spec,base=job
    name=f"{task}-{scene}.npz"
    tape=root/"runs/experience-tapes-v1"/name
    trial=root/"runs/experience-spectrum-v1"/name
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
        raise ValueError("Training record changed")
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
        raise ValueError("Require an unmodified CPU replay")
    if not 0<workers<=int(os.environ["SLURM_CPUS_PER_TASK"]):
        raise ValueError("Check CPU assignment")
    spec,base=freeze(folder)
    config=json.loads(cfg.read_text())["config"]
    jobs=[(task,scene,config,root,folder,spec,base) for scene in range(2100,2132) for task in reference.TASKS]
    print("Protocol",spec,flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,v in enumerate(pool.map(worker,jobs),1):
            print(i,*v,flush=True)
    print("Verified",len(jobs),"episodes",flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("folder",type=Path)
    ap.add_argument("--workers",type=int,default=3)
    args=ap.parse_args()
    run(args.root,args.folder,args.workers)
