"""Check the stored commands, proposal choices and physical replay for each episode."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import os

import numpy as np
from collect_response import sensors,contacts,names_for
from loop_plan import SETTINGS_SHA,sha
from response_design import WORLDS,HISTORY,HORIZON as H,deliver,choices


def check_commands(z,m):
    n=m["summary"]["ticks"]
    lag,mu=WORLDS[m["world"]]
    assert (lag,mu)==tuple(m["settings"]) and m["shift"]==21
    assert m["source"]==4
    source=WORLDS[m["source_setting"]]
    assert source[1]==mu and (source[0]!=lag)==(m["method"]=="wrong")
    u,v,a=z["original"],z["issued"],z["physical"]
    assert n==len(u)==len(a)==len(v)
    np.testing.assert_array_equal(u[:21],v[:21])
    np.testing.assert_array_equal(u[:21],a[:21])
    np.testing.assert_array_equal(a[21:,:12],v[21-lag:n-lag,:12])
    np.testing.assert_array_equal(a[:,12],v[:,12])
    first=np.flatnonzero(np.any(v!=u,axis=1))
    assert (int(first[0]) if len(first) else None)==m["first_change"]
    if m["method"]=="sync":
        np.testing.assert_array_equal(a[21:],u[21-lag:n-lag])
    hit=m["summary"]["success_tick"]
    assert (hit is not None)==m["summary"]["success"]
    assert n==min(m["deadline"],hit+15 if hit is not None else m["deadline"])
    assert m["retained"]==(bool(z["conditions"][hit+15]) if hit is not None and hit+15<=n else None)
    assert bool(z["conditions"][-1])==m["final_condition"]
    assert not m["summary"]["bad_rows"]
    trace=z["trace"]
    scores=z["activity"]
    assert len(trace)==len(scores)==len(range(21,n,H))
    for j,(t,k) in enumerate(trace):
        assert t==21+H*j
        if m["method"] in ("native","advance","both","sync"):
            assert k=={"native":0,"advance":1,"both":3,"sync":-1}[m["method"]]
        else:
            assert k==np.argmax(scores[j])
        if k>=0 and t+H<=n:
            starts=u[t:t+H]
            np.testing.assert_array_equal(v[t:t+H],choices(starts,-1 if starts[:,12].mean()>=.5 else 1)[k])
    return n


def replay(env,z,m):
    """Read the archived actuator path, without calling the model."""
    sim=env
    obs=sim.reset(m["scene"])
    assert sim.prompt==m["prompt"] and sim.max_ticks==m["deadline"]
    names=names_for(sim)
    ids=[sim.model.body(k).id for k in names]
    geometry={sim.model.geom(g).id:i for i,g in enumerate(names)}
    pads={int(g):(1 if "left" in name else 2) for g,name in sim.task._pad_ids.items()}
    fingers=sorted(pads)
    ordinary=sim.model.geom_friction[fingers,0].copy()
    paths={k:z[k] for k in ("hand","position","qpos","qvel","physical","touch","conditions")}
    count=0
    try:
        for t in range(len(paths["physical"])+1):
            if t==21:
                sim.model.geom_friction[fingers,0]=ordinary*WORLDS[m["world"]][1]
            if not np.array_equal(paths["qpos"][t],sim.data.qpos) or not np.array_equal(paths["qvel"][t],sim.data.qvel):
                raise ValueError(("State mismatch",m["method"],m["scene"],m["world"],t))
            hand,obj=sensors(sim,obs,ids)
            assert np.array_equal(paths["hand"][t],hand) and np.array_equal(paths["position"][t],obj)
            if t>0:
                # The contact data describe the preceding physics step.
                if t==21:
                    sim.model.geom_friction[fingers,0]=ordinary
                touch,b=contacts(sim,pads,geometry)
                if t==21:
                    sim.model.geom_friction[fingers,0]=ordinary*WORLDS[m["world"]][1]
                assert np.array_equal(touch,paths["touch"][t])
                count+=b
            assert bool(sim.task.condition(sim.data,obs.grip))==bool(paths["conditions"][t])
            if t<len(paths["physical"]):
                u=paths["physical"][t]
                obs=sim.step(u[:12],float(u[12]))
        assert sim.summary()==m["summary"] and count==m["contact_checks"]
    finally:
        sim.model.geom_friction[fingers,0]=ordinary
    return count


def check_group(args):
    from praxis_sim.config import SimConfig,from_dict
    from praxis_sim.env import SimEnv
    cfg,task,files=args
    config=from_dict(SimConfig,cfg)
    config.task.name=task
    config.scene.assets_dir=os.environ["PRAXIS_SIM_CACHE"]
    spec=config.env_config()
    spec.render=False
    rows=[]
    with SimEnv(spec) as env:
        for filename in files:
            with np.load(filename,allow_pickle=False) as z:
                m=json.loads(str(z["metadata"]))
                assert m["task"]==task
                n=check_commands(z,m)
                checks=replay(env,z,m)
                rows.append(dict(file=filename.name,sha=sha(filename),ticks=n,checked=checks))
    print(task,len(rows),sum(x["ticks"] for x in rows),flush=True)
    return rows


def run(settings,folder,dest,workers,worlds):
    assert sha(settings)==SETTINGS_SHA
    assert not os.environ.get("SLURM_JOB_GPUS")
    cfg=json.loads(settings.read_text())["config"]
    groups={}
    for file in sorted(folder.glob("*.npz")):
        with np.load(file,allow_pickle=False) as z:
            m=json.loads(str(z["metadata"]))
        if m["world"] in worlds:
            groups.setdefault(m["task"],[]).append(file)
    assert groups
    jobs=[(cfg,k,v) for k,v in groups.items()]
    if workers>1:
        with ProcessPoolExecutor(max_workers=min(workers,len(jobs))) as pool:
            batches=list(pool.map(check_group,jobs))
    else:
        batches=list(map(check_group,jobs))
    rows=[item for b in batches for item in b]
    dest.mkdir(exist_ok=False)
    info=dict(rows=rows,count=len(rows),ticks=sum(x["ticks"] for x in rows),checks=sum(x["checked"] for x in rows),
              source=sha(Path(__file__)),settings=SETTINGS_SHA)
    print("Verified",info["count"],info["ticks"],info["checks"])
    (dest/"complete.json").write_text(json.dumps(info,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("settings","folder","dest"):
        p.add_argument(name,type=Path)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--worlds",nargs="+",type=int,default=list(range(9)))
    run(**vars(p.parse_args()))
