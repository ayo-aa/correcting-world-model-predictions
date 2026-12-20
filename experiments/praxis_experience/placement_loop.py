"""Whole episodes with fresh Praxis observations and a persistent command queue."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch

import cpu_praxis as cpu
from closed_loop import array_hash, atomic, frame, initial_hash, observation_hash, policy_call
from collect_response import sensors, contacts, names_for
from placement_control import Predictor, METHODS, SOURCE, prior_record
from placement_goal import extract
from compare_feedback import Past
from response_design import GROUPS, WORLDS, HISTORY, HORIZON as H, deliver
from loop_plan import sha,SETTINGS_SHA

TASKS=GROUPS["bowl"]+GROUPS["stack"]
ORDER=(7,8,0,1,2,3,4,5,6)


def wrong(i):
    d,c=WORLDS[i]
    return next(j for j,(d1,c1) in enumerate(WORLDS) if c1==c and d1!=d)


def environment(cfg,task,render=True):
    from praxis_sim.config import SimConfig,from_dict
    from praxis_sim.env import SimEnv
    config=from_dict(SimConfig,cfg)
    config.task.name=task
    config.scene.assets_dir=os.environ["PRAXIS_SIM_CACHE"]
    opts=config.env_config()
    opts.render=render
    opts.render_overview=False
    opts.scene.overview_width=opts.scene.overview_height=0
    return SimEnv(opts)


def cached_call(session,obs,seed,prefix,memo):
    """Reuse the raw sample only when the entire observation history matches."""
    fingerprint=observation_hash(obs,session.state.prompt,seed)
    key=array_hash(prefix,fingerprint)
    sample=memo.get(key)
    stored=None if sample is None else (fingerprint,sample[0],"")
    stamp,latent,u,depth=policy_call(session,obs,seed,stored)
    assert stamp==fingerprint
    if sample is None:
        memo[key]=(latent,u.copy())
    else:
        np.testing.assert_array_equal(u,sample[1])
    return key,latent,u,depth,sample is not None


def episode(sim,scene,label,index,policy,memory,pipe,memo,protocol,save_movie=False):
    from praxis.sim.loop import FrameCheck,History
    begin=time.monotonic()
    lag,mu=WORLDS[index]
    obs=sim.reset(scene)
    goal=extract(sim,names_for(sim))
    bodies=[sim.model.body(k).id for k in names_for(sim)]
    geom={sim.model.geom(k).id:i for i,k in enumerate(names_for(sim))}
    size=sim.model.geom_size[list(geom)].copy()
    pads={int(g):(1 if "left" in name else 2) for g,name in sim.task._pad_ids.items()}
    ids=sorted(pads)
    coefficient=sim.model.geom_friction[ids,0].copy()
    seed=scene*1000
    auth=initial_hash(sim)
    session=pipe.session(prompt=sim.prompt,seed=seed,control_mode="droid_impedance",
                         max_context_chunks=1,exec_horizon=24,skip_last_video=True)
    session.overlap_expert=session.pair_cfg=False
    hist,check=History(),FrameCheck()
    hist.push(obs)
    check(obs)
    logs=dict(original=[],issued=[],physical=[],hand=[],position=[],conditions=[],touch=[],
              qpos=[],qvel=[],trace=[],activity=[],estimates=[],frames=[],latent=[],prefix=[],
              changes=[],timing=[],images=[])
    def observe():
        hand,x=sensors(sim,obs,bodies)
        z,n=contacts(sim,pads,geom)
        logs["position"].append(x)
        logs["hand"].append(hand)
        logs["conditions"].append(bool(sim.task.condition(sim.data,obs.grip)))
        logs["touch"].append(z)
        logs["qpos"].append(sim.data.qpos.copy())
        logs["qvel"].append(sim.data.qvel.copy())
        if save_movie:
            logs["frames"].append(frame(obs))
        return n
    observe()
    finish=sim.max_ticks
    hit=None
    retained=None
    first_change=None
    checked=0
    prefix=""
    try:
        while obs.tick<finish:
            k=len(logs["prefix"])
            t=time.monotonic()
            logs["images"].append(frame(hist.latest))
            prefix,latent,u,depth,cached=cached_call(session,hist.obs_dict(),seed+k,prefix,memo)
            assert depth==min(k,1) and session.state.chunk_index==k+1
            logs["prefix"].append(prefix)
            logs["latent"].append(latent)
            mid=time.monotonic()
            for offset in ([0,H] if k else [0]):
                if obs.tick>=finish:
                    break
                start=obs.tick
                if not k:
                    request=u
                    actual=issued=u.copy()
                else:
                    if start==21:
                        sim.model.geom_friction[ids,0]=mu*coefficient
                    request=u[offset:offset+H]
                    issued,choice,passes,prediction=policy.select(label,memory,goal,request,
                        logs["original"],logs["issued"],logs["hand"],logs["position"],size)
                    logs["trace"].append((start,choice))
                    logs["activity"].append(passes)
                    logs["estimates"].append(prediction)
                    actual=deliver(np.asarray(logs["issued"][-HISTORY:]),issued,lag)
                for native,asked,performed in zip(request,issued,actual,strict=True):
                    if obs.tick>=finish:
                        break
                    different=not np.array_equal(native,asked)
                    if different and first_change is None:
                        first_change=obs.tick
                    logs["changes"].append(different)
                    logs["original"].append(native)
                    logs["issued"].append(asked)
                    logs["physical"].append(performed)
                    obs=sim.step(performed[:12],float(performed[12]))
                    check(obs)
                    hist.push(obs)
                    assert obs.tick==len(logs["issued"])
                    checked+=observe()
                    if hit is None and obs.status.success:
                        hit=obs.tick
                        finish=min(finish,hit+15)
                    if hit is not None and obs.tick==hit+15:
                        retained=logs["conditions"][-1]
            logs["timing"].append((mid-t,time.monotonic()-mid,int(cached)))
            if check.bad_ticks:
                raise RuntimeError("Camera integrity check failed")
            if k in (0,1):
                cpu.log("call",k,label,obs.tick,"policy",round(mid-t,3),"stepping",round(time.monotonic()-mid,3))
    finally:
        sim.model.geom_friction[ids,0]=coefficient
    r=sim.summary()
    assert r["success"]==(hit is not None) and r["ticks"]==obs.tick==finish
    if r["bad_rows"] or not all(np.isfinite(np.array(logs[key])).all() for key in ("hand","position","issued","physical")):
        raise RuntimeError("Invalid execution")
    metadata=dict(protocol=protocol,task=sim.task.name,prompt=sim.prompt,goal=asdict(goal),
                  scene=scene,seed=seed,method=label,world=index,settings=WORLDS[index],initial=auth,
                  shift=21,source=SOURCE,source_setting=wrong(index) if label=="wrong" else index,
                  contact_checks=checked,first_change=first_change,job=os.environ.get("SLURM_JOB_ID"),
                  renderer=sim.cameras.renderer,platform=torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU",
                  duration=time.monotonic()-begin,deadline=sim.max_ticks,retained=retained,
                  final_condition=logs["conditions"][-1],early_stop=obs.tick<sim.max_ticks,
                  summary=r)
    return metadata,dict(**{k:np.asarray(a) for k,a in logs.items()},size=size)


def identity(models,past):
    files=("placement_loop.py","placement_control.py","placement_goal.py","PLACEMENT_EVALUATION.md",
           "response_design.py","physical_gru.py","closed_loop.py","praxis_device.py","compare_feedback.py",
           "transition_panel.py","response_controls.py","balanced_response.py","collect_response.py")
    info=dict(code={k:sha(Path(__file__).with_name(k)) for k in files},weights=models.hashes,
              source=sha(past/"support.npz"),settings=SETTINGS_SHA)
    return json.dumps(info,sort_keys=True)


def run(a):
    from praxis_sim import gl
    gl.prepare(backend="egl",cache_dir=Path(os.environ["XDG_CACHE_HOME"]))
    import praxis_device as device
    torch.set_num_threads(1)
    torch.manual_seed(112)
    device.verify()
    runpath=a.root/"runs"
    p=runpath/"response-support-v1"
    policy=Predictor([runpath/m for m in a.models])
    past=Past(p,"cpu")
    protocol=identity(policy,p)
    cfgfile=runpath/"option-b-capture-v2/settings.json"
    assert sha(cfgfile)==SETTINGS_SHA
    cfg=json.loads(cfgfile.read_text())["config"]
    with environment(cfg,TASKS[a.tasks[0]]) as test:
        obs=test.reset(23999)
        cpu.log("Renderer",test.cameras.renderer,obs.exterior.shape)
        assert np.std(obs.exterior)>1. and np.std(obs.wrist)>1.
    out=runpath/a.output
    out.mkdir(exist_ok=True)
    end=int(os.environ["SLURM_JOB_END_TIME"])
    assert len(a.methods)==len(set(a.methods)) and len(a.tasks)==len(set(a.tasks))
    with torch.inference_mode():
        pipe,_=device.load(a.root)
        for block in a.blocks:
            for task in a.tasks:
                scene=(23000+100*block if block>=0 else 22900)+task
                memo={}
                with environment(cfg,TASKS[task]) as sim:
                    for index in a.worlds:
                        for label in a.methods:
                            name=f"{scene}-{TASKS[task]}-w{index}-{label}"
                            dest=out/(name+".npz")
                            if dest.exists():
                                with np.load(dest,allow_pickle=False) as d:
                                    meta=json.loads(str(d["metadata"]))
                                    if meta["protocol"]!=protocol or meta["scene"]!=scene or meta["method"]!=label or meta["world"]!=index:
                                        raise ValueError("Existing trial differs from plan")
                                continue
                            if time.time()>end-a.stop:
                                cpu.log("Resume at",name)
                                return
                            if shutil.disk_usage(runpath).free<12*1024**3:
                                raise OSError("Shared storage reserve reached")
                            prior=prior_record(past,SOURCE,wrong(index) if label=="wrong" else index)
                            memory=policy.observe(label,prior)
                            cpu.log("Start",name)
                            meta,data=episode(sim,scene,label,index,policy,memory,pipe,memo,protocol,
                                              task in a.movie_tasks and label in a.movie_methods and index in a.movie_worlds)
                            assert not dest.exists()
                            atomic(dest,metadata=json.dumps(meta,sort_keys=True,allow_nan=False),**data)
                            cpu.log("Complete",name,meta["summary"]["success"],meta["retained"],meta["first_change"],
                                    round(meta["duration"],2),len(memo))
    cpu.log("Finished assigned episodes")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("output",help="A single directory name under runs")
    p.add_argument("--tasks",type=int,choices=range(9),nargs="+",required=True)
    p.add_argument("--worlds",type=int,choices=range(9),nargs="+",default=ORDER)
    p.add_argument("--methods",nargs="+",choices=METHODS,default=METHODS)
    p.add_argument("--models",nargs="+",required=True)
    p.add_argument("--blocks",type=int,nargs="+",default=[0])
    p.add_argument("--movie-tasks",type=int,nargs="*",default=[])
    p.add_argument("--movie-methods",nargs="*",default=[])
    p.add_argument("--movie-worlds",type=int,nargs="*",default=[])
    p.add_argument("--stop",type=int,default=60)
    a=p.parse_args()
    if Path(a.output).name!=a.output or a.output.startswith("."):
        raise ValueError("Invalid output name")
    run(a)
