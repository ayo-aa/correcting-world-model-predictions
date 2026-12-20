"""Branch ordinary placement and development traces at a fixed arm delay of zero."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import shutil
import numpy as np

from collect_response import (SETTINGS_SHA, contacts, execute, names_for, read_trace, reset_branch,
                              sensors, sha, snapshot)
from response_design import HISTORY, HORIZON as H, GROUP, GROUPS, choices

TASKS=GROUPS["bowl"]+GROUPS["stack"]
LEVELS=(1.,.35,1.6)
LABELS=("original","closure","earlier","later","tighter","looser")


def intervene(past,plan):
    """Use the original closure intervention plus changes at fixed arm positions."""
    assert plan.shape==(H,13) and past.shape==(HISTORY,13)
    sign=-1 if plan[:,12].mean()>=.5 else 1
    candidates=np.repeat(plan[None],len(LABELS),axis=0)
    candidates[1]=choices(plan,sign)[2]
    g=plan[:,12]
    candidates[2,:,12]=g[np.minimum(np.arange(H)+2,H-1)]
    candidates[3,:,12]=np.r_[past[-2:,12],g[:-2]]
    for k,s in ((4,1),(5,-1)):
        candidates[k,:,12]=np.clip(g+s*.14*np.minimum(np.arange(H)/3.,1.),0.,1.)
    candidates[:,0]=plan[0]
    assert np.all(candidates[:,:,:12]==plan[:,:12])
    return candidates


def source_history(src):
    with np.load(src,allow_pickle=False) as z:
        m=json.loads(str(z["metadata"]))
        if "original" in z:
            assert m["world"]==0 and m["method"]=="native"
            np.testing.assert_array_equal(z["original"],z["physical"])
            actions=z["physical"]
            ticks=[int(t) for t,k in z["trace"] if int(t)+H<=len(actions)]
            assert ticks==list(range(21,len(actions)-H+1,H))
            return m,actions,ticks,(z["qpos"],z["qvel"])
    m,u,ticks,_,q,kind=read_trace(src)
    assert q is not None and GROUP[m["task"]] in ("train","validation")
    return m,u,ticks,q


def build(env,src):
    m,u,ticks,q=source_history(src)
    obs=env.reset(m["scene"])
    assert m["task"]==env.task.name and m["prompt"]==env.prompt and len(ticks)>0
    names=names_for(env)
    bodies=[env.model.body(n).id for n in names]
    geometry={env.model.geom(n).id:i for i,n in enumerate(names)}
    pads={int(g):(1 if "left" in s else 2) for g,s in env.task._pad_ids.items()}
    ids=sorted(pads)
    assert min(env.model.geom_priority[ids])>max(env.model.geom_priority[list(geometry)])
    base=env.model.geom_friction[ids,0].copy()
    size=env.model.geom_size[list(geometry)].copy()
    hand,position,code,flags,before=[],[],[],[],{}
    for t in range(len(u)+1):
        np.testing.assert_array_equal(q[0][t],env.data.qpos)
        np.testing.assert_array_equal(q[1][t],env.data.qvel)
        h,x=sensors(env,obs,bodies)
        hand.append(h)
        position.append(x)
        code.append(contacts(env,pads,geometry)[0])
        flags.append(bool(obs.status.success))
        if t in ticks:
            before[t]=snapshot(env)
        if t<len(u):
            obs=env.step(u[t,:12],float(u[t,12]))
    samples=[]
    checked=0
    try:
        for t in ticks:
            past=u[t-HISTORY:t]
            menu=intervene(past,u[t:t+H])
            worlds=[]
            for c in LEVELS:
                env.model.geom_friction[ids,0]=base*c
                outcomes=[]
                for candidate in menu:
                    reset_branch(env,before[t])
                    h,x,z,f,n=execute(env,candidate,pads,geometry,bodies,before[t][0])
                    checked+=n
                    assert not f[3]
                    outcomes.append((h,x,z,f))
                worlds.append(tuple(np.stack(v) for v in zip(*outcomes,strict=True)))
            h,x,z,f=[np.stack(v) for v in zip(*worlds,strict=True)]
            for actual,source in ((h,hand),(x,position),(z,code)):
                np.testing.assert_array_equal(actual[0,0],source[t+1:t+H+1])
            assert f[0,0,0]==flags[t+H]
            # Repeat the first branch after the changed-friction executions.
            env.model.geom_friction[ids,0]=base
            reset_branch(env,before[t])
            again=execute(env,menu[0],pads,geometry,bodies,before[t][0])
            for a,b in zip((h,x,z,f),again[:-1],strict=True):
                np.testing.assert_array_equal(a[0,0],b)
            samples.append((t,past,hand[t-HISTORY:t+1],position[t-HISTORY:t+1],menu,h,x,z,f,flags[t],code[t]))
    finally:
        env.model.geom_friction[ids,0]=base
    keys=("tick","past","prior_hand","prior_obj","requested","hand","obj","touch","flags","already","touch0")
    data={k:np.stack(v) for k,v in zip(keys,zip(*samples,strict=True),strict=True)}
    for k,v in data.items():
        if np.issubdtype(v.dtype,np.floating):
            assert np.isfinite(v).all()
            data[k]=v.astype(np.float32)
    return dict(task=m["task"],scene=m["scene"],settings=LEVELS,menu=LABELS,
                group=GROUP[m["task"]],size=size,source=sha(src),checked=checked,**data)


def worker(job):
    from praxis_sim.config import SimConfig,from_dict
    from praxis_sim.env import SimEnv
    cfg,task,sources,dest=job
    config=from_dict(SimConfig,cfg)
    config.task.name=task
    config.scene.assets_dir=os.environ["PRAXIS_SIM_CACHE"]
    spec=config.env_config()
    spec.render=False
    rows=[]
    with SimEnv(spec) as env:
        for src in sources:
            x=build(env,src)
            file=dest/src.name
            with file.open("xb") as h:
                np.savez_compressed(h,**x)
            rows.append(dict(file=file.name,sha=sha(file),ticks=len(x["tick"]),checked=x["checked"]))
    print(task,len(sources),sum(v["ticks"] for v in rows),flush=True)
    return rows


def run(settings,folder,dest,blocks,workers,training):
    assert not os.environ.get("SLURM_JOB_GPUS")
    assert workers<=int(os.environ.get("SLURM_CPUS_PER_TASK",workers))
    assert sha(settings)==SETTINGS_SHA
    spec=json.loads(settings.read_text())["config"]
    assert shutil.disk_usage(folder).free>4*1024**3
    inputs={}
    if training:
        from collect_response import episode_jobs
        base=folder/"experience-loop-v2"
        for method in ("nominal","raw","normal_active","pair_fixed","context","anchor_active"):
            for filename in episode_jobs(folder,("train","validation"),method):
                assert filename.parent==base
                with np.load(filename) as z:
                    m=json.loads(str(z["metadata"]))
                if GROUP[m["task"]]=="validation" and method!="nominal":
                    continue
                inputs.setdefault(m["task"],[]).append(filename)
    else:
        for i,t in enumerate(TASKS):
            inputs[t]=[folder/f"{23000+i+100*b}-{t}-w0-native.npz" for b in blocks]
    paths=[p for seq in inputs.values() for p in seq]
    assert paths and all(p.is_file() for p in paths) and len(set(paths))==len(paths)
    dest.mkdir(exist_ok=False)
    jobs=[(spec,k,files,dest) for k,files in inputs.items()]
    with ProcessPoolExecutor(max_workers=min(workers,len(jobs))) as pool:
        rows=[i for batch in pool.map(worker,jobs) for i in batch]
    info=dict(rows=rows,ticks=sum(q["ticks"] for q in rows),checked=sum(q["checked"] for q in rows),
              settings=SETTINGS_SHA,program=sha(Path(__file__)),design=sha(Path(__file__).with_name("CONTACT_EVALUATION.md")),
              job=os.environ.get("SLURM_JOB_ID"),training=training)
    print("Total",len(rows),info["ticks"],info["checked"])
    (dest/"complete.json").write_text(json.dumps(info,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("settings","folder","dest"):
        p.add_argument(k,type=Path)
    p.add_argument("--blocks",type=int,nargs="+",default=[0])
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--training",action="store_true")
    run(**vars(p.parse_args()))
