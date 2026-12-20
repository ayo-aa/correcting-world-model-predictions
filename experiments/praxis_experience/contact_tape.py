"""Follow a grip intervention with the same recorded later commands."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import os
import shutil

import numpy as np
from collect_response import (SETTINGS_SHA, snapshot, reset_branch, contacts,
                              names_for, sha, execute)
from contact_panel import LEVELS, LABELS, intervene, source_history
from response_design import HISTORY, HORIZON as H

TIMES = (12,24,48,96)


def first_probe(tick, already, hand, position, plan):
    return (tick>=21 and not already and
            np.linalg.norm(position-hand[4:7],axis=-1).min()<.06 and
            plan[:,12].max()-hand[3]>.10)


def evaluate(env, path, panel):
    m,u,ticks,(q,v) = source_history(path)
    with np.load(panel,allow_pickle=False) as file:
        z = {k:file[k] for k in file.files}
    assert str(z["source"])==sha(path) and z["tick"].tolist()==ticks
    assert tuple(z["menu"])==LABELS and tuple(z["settings"])==LEVELS
    obs=env.reset(m["scene"])
    assert (env.prompt,env.task.name)==(m["prompt"],m["task"])
    names=names_for(env)
    geom={env.model.geom(k).id:i for i,k in enumerate(names)}
    bodies=[env.model.body(k).id for k in names]
    pads={int(g):(1 if "left" in name else 2) for g,name in env.task._pad_ids.items()}
    ids=sorted(pads)
    base=env.model.geom_friction[ids,0].copy()
    record={}
    for t in range(len(u)+1):
        np.testing.assert_array_equal(env.data.qpos,q[t])
        np.testing.assert_array_equal(env.data.qvel,v[t])
        if t in ticks:
            record[t]=snapshot(env)
        if t<len(u):
            obs=env.step(u[t,:12],float(u[t,12]))
    assert env.summary()==m["summary"]
    selected=None
    n=checked=0
    rows=[]
    try:
        for i,t in enumerate(ticks):
            if z["already"][i]:
                continue
            actions=intervene(u[t-HISTORY:t],u[t:t+H])
            np.testing.assert_array_equal(actions.astype(np.float32),z["requested"][i])
            match=first_probe(t,z["already"][i],z["prior_hand"][i,-1],
                              z["prior_obj"][i,-1],z["requested"][i,0])
            if match and selected is None:
                selected=int(t)
            outcomes=[]
            for j,factor in enumerate(LEVELS[1:],1):
                env.model.geom_friction[ids,0]=base*factor
                results=[]
                for a,commands in enumerate(actions):
                    reset_branch(env,record[t])
                    h,x,c,f,k=execute(env,commands,pads,geom,bodies,record[t][0])
                    n+=H
                    checked+=k
                    for value,key in ((h,"hand"),(x,"obj"),(c,"touch"),(f,"flags")):
                        np.testing.assert_array_equal(np.asarray(value,dtype=z[key].dtype),z[key][i,j,a])
                    for cmd in u[t+H:]:
                        if env.task.status.success:
                            break
                        obs=env.step(cmd[:12],float(cmd[12]))
                        n+=1
                        checked+=contacts(env,pads,geom)[1]
                    assert env.arm.bad_rows==record[t][0][4]
                    hit=env.task.status.success_tick
                    delay=int(hit-t) if hit is not None else -1
                    assert delay==-1 or 0<delay<=len(u)-t
                    assert bool(f[0])==(0<delay<=H)
                    results.append(delay)
                outcomes.append(results)
            rows.append(dict(tick=t,remaining=len(u)-t,hits=outcomes))
    finally:
        env.model.geom_friction[ids,0]=base
    assert len(rows)==int((~z["already"]).sum())
    return dict(task=m["task"],scene=m["scene"],first=selected,rows=rows,steps=n,
                contacts=checked,file=path.name,source=sha(path),panel=sha(panel))


def worker(args):
    from praxis_sim.config import SimConfig,from_dict
    from praxis_sim.env import SimEnv
    cfg,src,panel=args
    with np.load(panel,allow_pickle=False) as z:
        task=str(z["task"])
    config=from_dict(SimConfig,cfg)
    config.task.name=task
    config.scene.assets_dir=os.environ["PRAXIS_SIM_CACHE"]
    spec=config.env_config()
    spec.render=False
    with SimEnv(spec) as env:
        row=evaluate(env,src,panel)
    print(row["scene"],task,len(row["rows"]),row["steps"],flush=True)
    return row


def run(settings,source,panel,dest,workers):
    assert sha(settings)==SETTINGS_SHA and not os.environ.get("SLURM_JOB_GPUS")
    assert workers<=int(os.environ.get("SLURM_CPUS_PER_TASK",workers))
    assert shutil.disk_usage(panel).free>2*1024**3
    info=json.loads((panel/"complete.json").read_text())
    assert not info["training"] and info["program"]==sha(Path(__file__).with_name("contact_panel.py"))
    cfg=json.loads(settings.read_text())["config"]
    files=[]
    for row in info["rows"]:
        path=panel/row["file"]
        assert sha(path)==row["sha"]
        files.append((cfg,source/row["file"],path))
    with ProcessPoolExecutor(max_workers=min(workers,len(files))) as pool:
        data=list(pool.map(worker,files))
    assert len(set(r["scene"] for r in data))==len(data)==len(files)
    result=dict(rows=data,panel=sha(panel/"complete.json"),job=os.environ.get("SLURM_JOB_ID"),
        code=sha(Path(__file__)),design=sha(Path(__file__).with_name("CONTACT_HORIZON.md")),settings=SETTINGS_SHA)
    dest.mkdir(exist_ok=False)
    (dest/"complete.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("settings","source","panel","dest"):
        p.add_argument(name,type=Path)
    p.add_argument("--workers",type=int,default=8)
    run(**vars(p.parse_args()))
