"""Record independent natural Praxis episodes for a contact-transfer experiment."""
from __future__ import annotations

from pathlib import Path
import argparse
import json
import os
import shutil
import time

import numpy as np

from loop_plan import SETTINGS_SHA,sha
from response_design import GROUPS


def plan():
    """Keep fit, step selection, experience, and target scenes distinct."""
    for task_id,t in enumerate(GROUPS["train"]):
        for j in range(20):
            yield "fit",t,41000+100*task_id+j
    for j in range(16):
        yield "select","cube_in_tray",42000+j
    for t,base in (("lift_cube",43000),("cube_in_tray",43100)):
        for j in range(12):
            yield "practice",t,base+j
    for task_id,t in enumerate(GROUPS["bowl"]+GROUPS["stack"]):
        for j in range(6):
            yield "test",t,44000+100*task_id+j


def filename(role,task,scene):
    return f"{role}-{scene}-{task}.npz"


def record(sim,pipe,role,t,scene,file,code,job):
    from praxis.sim.loop import FrameCheck, History
    from closed_loop import policy_call,atomic,initial_hash,frame
    obs=sim.reset(scene)
    seed=1000*scene
    assert t==sim.task.name
    desc=dict(scene=scene,seed=seed,role=role,task=t,world=0,method="native",prompt=sim.prompt,
              code=code,initial=initial_hash(sim),deadline=sim.max_ticks,job=job)
    session=pipe.session(prompt=sim.prompt,seed=seed,control_mode="droid_impedance",
                         max_context_chunks=1,exec_horizon=24,skip_last_video=True)
    session.overlap_expert=session.pair_cfg=False
    hist,check=History(),FrameCheck()
    q,v,actions,latents,stamps,steps,images=[],[],[],[],[],[],[]
    def observe(obs):
        check(obs)
        hist.push(obs)
        q.append(sim.data.qpos.copy())
        v.append(sim.data.qvel.copy())
    observe(obs)
    end=sim.max_ticks
    hit=None
    while obs.tick<end:
        turn=len(stamps)
        images.append(frame(hist.latest))
        stamp,latent,u,depth=policy_call(session,hist.obs_dict(),seed+turn)
        assert depth==min(turn,1)
        first=obs.tick
        for command in u:
            actions.append(command)
            obs=sim.step(command[:12],float(command[12]))
            observe(obs)
            if hit is None and obs.status.success:
                hit=obs.tick
                end=min(end,hit+15)
            if obs.tick==end:
                break
        latents.append(latent)
        stamps.append(stamp)
        steps.append((first,obs.tick-first,depth,seed+turn))
        assert len(actions)==obs.tick and not check.bad_ticks
    desc["summary"]=sim.summary()
    assert hit==desc["summary"]["success_tick"] and not desc["summary"]["bad_rows"]
    assert (hit is not None)==desc["summary"]["success"]
    assert len(actions)==len(q)-1 and len(actions)>=33
    trace=[(s,0) for s in range(21,len(actions),12)]
    assert all(any(b<=s and s+12<=b+n for b,n,*_ in steps) for s,k in trace if s+12<=len(actions))
    atomic(file,metadata=json.dumps(desc,sort_keys=True,allow_nan=False),qpos=q,qvel=v,original=actions,
           physical=actions,trace=trace,latent=latents,inputs=stamps,steps=steps,images=images)
    return len(actions)


def run(root,folder):
    import torch
    import praxis_device as device
    import cpu_praxis as cpu
    from placement_loop import environment
    from praxis_sim import gl
    gl.prepare(backend="egl",cache_dir=Path(os.environ["XDG_CACHE_HOME"]))
    assert Path(folder).name==folder
    torch.set_num_threads(1)
    torch.manual_seed(81792)
    device.verify()
    code={k:sha(Path(__file__).with_name(k)) for k in
          ("contact_scenes.py","response_design.py","closed_loop.py","praxis_device.py","placement_loop.py",
           "CONTACT_TRANSFER.md","CONTACT_EVALUATION.md")}
    settings=root/"runs/option-b-capture-v2/settings.json"
    assert sha(settings)==SETTINGS_SHA
    cfg=json.loads(settings.read_text())["config"]
    job=os.environ["SLURM_JOB_ID"]
    end=int(os.environ["SLURM_JOB_END_TIME"])
    dest=root/"runs"/folder
    dest.mkdir(exist_ok=True)
    todo=list(plan())
    assert len(todo)==len(set(r[2] for r in todo))==214
    inputs=[]
    with environment(cfg,"lift_cube") as sim:
        o=sim.reset(40999)
        cpu.log("Renderer",sim.cameras.renderer,o.exterior.shape)
        assert np.std(o.exterior)>1. and np.std(o.wrist)>1.
    with torch.inference_mode():
        pipe,_=device.load(root)
        for role,task in dict.fromkeys((i,t) for i,t,_ in todo):
            with environment(cfg,task) as sim:
                for r,t,scene in todo:
                    if t!=task or role!=r:
                        continue
                    file=dest/filename(r,t,scene)
                    if file.exists():
                        with np.load(file,allow_pickle=False) as z:
                            m=json.loads(str(z["metadata"]))
                        assert (m["role"],m["scene"],m["task"],m["code"])==(r,scene,t,code)
                    else:
                        if time.time()>end-75:
                            cpu.log("Resume",file.name)
                            return
                        assert shutil.disk_usage(root).free>12*1024**3
                        n=record(sim,pipe,r,t,scene,file,code,job)
                        cpu.log("Complete",scene,t,n)
                    inputs.append(dict(file=file.name,sha=sha(file),role=r,task=t,scene=scene))
    assert len(inputs)==len(todo)
    with (dest/"complete.json").open("x") as f:
        json.dump(dict(settings=SETTINGS_SHA,code=code,rows=inputs),f,indent=2)
    cpu.log("Finished",len(inputs))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("folder")
    run(**vars(p.parse_args()))
