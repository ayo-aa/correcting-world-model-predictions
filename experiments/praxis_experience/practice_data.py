"""Collect independent observations for the decision to seek additional practice."""
from __future__ import annotations
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import os
import numpy as np

import bounded_stream as panel
from collect_response import SETTINGS_SHA,contacts,names_for,reset_branch,sha,snapshot
from joint_response import require,mechanics,controller
from response_design import GROUPS

HERE=Path(__file__).resolve().parent
FIT="contact-scenes-v1"
PARENT="bab67c53ebb6836cc9176d9831182656502743ce34d38885f6a059fc5fc75f11"
NOMINAL=4
ROLES={"fit":(1152,432971,16,0),"validation":(144,432972,4,16),"evaluation":(432,432973,12,0)}
VERSIONS=("practice_data.py","SELECTIVE_PRACTICE.md","joint_probes.py","joint_response.py",
          "bounded_stream.py","collect_response.py","joint_stream.py","response_design.py")
SOURCES={"fit":(FIT,PARENT),"validation":(FIT,PARENT),"evaluation":(panel.SOURCE,panel.SRC)}
START=21
LENGTH=12
EXTRA=5
ACTIONS=("routine","routine","reversals","routine","routine","routine")


def design(role):
    """The last group supplies ordinary movements. Columns 1 and 2 share their starting state."""
    count,seed,w,_=ROLES[role]
    r=np.random.default_rng(seed)
    total=5*count
    group=np.repeat(np.arange(5),count)
    motor=r.uniform([[-.012],[-.4]],[[.012],[.6]],size=(total,2,7))
    motor[group==0,1]=0.
    motor[group==1,0]=0.
    motor[group==NOMINAL]=0.
    if role!="evaluation":
        tasks=r.random((total,6)).argsort(1)[:,:4]
        goals=w*tasks+r.integers(w,size=tasks.shape)
    else:
        goals=np.empty((total,5),int)
        for g in range(5):
            sl=slice(g*count,(g+1)*count)
            prev=r.permutation(np.arange(count)%24)
            goals[sl,0]=prev
            for j in range(2):
                ids=np.where(prev//12==j)[0]+g*count
                goals[ids,1]=12*(1-j)+r.permutation(np.arange(len(ids))%12)
            # A cyclic task assignment gives each future column full layout balance.
            first=r.permutation(np.arange(count)%9)
            offsets=r.permutation(9)[:3]
            for k,offset in enumerate(offsets):
                task=(first+offset)%9
                for t in range(9):
                    ids=np.where(task==t)[0]+g*count
                    goals[ids,2+k]=12*t+r.permutation(np.arange(len(ids))%12)
    order=r.permutation(total)
    ix=np.insert(goals,2,goals[:,1],axis=1)
    return dict(schedule=ix[order],arm=motor[order],group=group[order])


def plan(runs,role):
    name,digest=SOURCES[role]
    source=runs/name/"complete.json"
    require(sha(source)==digest,"Changed practice source")
    m=json.loads(source.read_text())
    require(m["settings"]==SETTINGS_SHA,"Simulator settings changed")
    d=design(role)
    s=d["schedule"]
    if role=="evaluation":
        banks=(("calibrate",("lift_cube","cube_in_tray"),0,3),
               ("fresh",GROUPS["bowl"]+GROUPS["stack"],3,6))
    else:
        banks=(("fit",GROUPS["train"],0,5),)
    _,_,w,a=ROLES[role]
    jobs=[]
    for bank,labels,j,k in banks:
        for i,task in enumerate(labels):
            rows=sorted([e for e in m["rows"] if e["role"]==bank and e["task"]==task],key=lambda e:e["scene"])[a:a+w]
            require(len(rows)==w,"Changed layout bank")
            for local,rec in enumerate(rows):
                index=np.argwhere(s[:,j:k]==i*w+local)
                index[:,1]+=j
                require(len(index)>0,"Missing practice or target observations")
                jobs.append((rec,index))
    require(len({e["file"] for e,idx in jobs})==len(jobs)
            and sum(len(idx) for _,idx in jobs)==s.size,"Duplicate or missing scenes")
    return d,jobs


def execute(env,base,sequence,truth,pads,geom):
    reset_branch(env,base)
    touched=False
    total=env.arm.ik_misses
    before_bad=env.arm.bad_rows
    with mechanics(env.arm,truth),controller(env.arm) as log:
        for cmd in sequence:
            env.step(cmd[:12],float(cmd[12]))
            touched|=bool(contacts(env,pads,geom)[0].any())
    a,b,edits,z,y,limited=map(np.stack,zip(*log,strict=True))
    require(not edits.any() and env.arm.bad_rows==before_bad and len(log)==LENGTH,
            "Changed practice movement")
    np.testing.assert_array_equal(a[1:],b[:-1])
    np.testing.assert_array_equal(z[1:],y[:-1])
    return np.vstack((a[:1],b)),np.vstack((z[:1],y)),(touched,limited.any(),env.arm.ik_misses>total)


def worker(job):
    from praxis_sim.config import SimConfig,from_dict
    from praxis_sim.env import SimEnv
    from joint_probes import movements
    cfg,parent,out,entry,index,motors=job
    file=parent/entry["file"]
    require(file.parent==parent and sha(file)==entry["sha"],"Changed nominal plan")
    with np.load(file,allow_pickle=False) as f:
        u=f["original"][:START+LENGTH]
        np.testing.assert_array_equal(f["physical"][:len(u)],u)
        q=f["qpos"][START]
        v=f["qvel"][START]
    c=from_dict(SimConfig,cfg)
    c.task.name=entry["task"]
    c.scene.assets_dir=os.environ["PRAXIS_SIM_CACHE"]
    spec=c.env_config()
    spec.render=False
    cmd=np.empty((len(index),LENGTH+1,7))
    observed=np.empty_like(cmd)
    flags=np.empty((len(index),3),bool)
    with SimEnv(spec) as env:
        env.reset(entry["scene"])
        for row in u[:START]:
            env.step(row[:12],float(row[12]))
        np.testing.assert_array_equal(q,env.data.qpos)
        np.testing.assert_array_equal(v,env.data.qvel)
        before=snapshot(env)
        geom={env.model.geom(n).id:i for i,n in enumerate(names_for(env))}
        pads={int(g):1 if "left" in name else 2 for g,name in env.task._pad_ids.items()}
        routine=u[START:]
        special=index[:,1]==2
        extra=movements(env.arm,routine)[EXTRA] if special.any() else None
        for j,p in enumerate(motors):
            cmd[j],observed[j],flags[j]=execute(env,before,extra if special[j] else routine,p,pads,geom)
        for mask in (special,~special):
            if mask.any():
                x=cmd[mask]
                np.testing.assert_array_equal(x,np.broadcast_to(x[0],x.shape))
        np.testing.assert_array_equal(observed[:,0],np.broadcast_to(observed[0,0],observed[:,0].shape))
    path=out/file.name
    with path.open("xb") as f:
        np.savez_compressed(f,index=index,commands=cmd,sensors=observed,flags=flags)
    print(entry["scene"],len(index),flush=True)
    return dict(file=file.name,sha=sha(path),count=len(index),source=entry["sha"],
                task=entry["task"],scene=entry["scene"])


def identity(role):
    return dict(format="selective-practice-v1",role=role,seed=ROLES[role][1],source=SOURCES[role][1],
                scripts={k:sha(HERE/k) for k in VERSIONS},settings=SETTINGS_SHA)


def run(runs,out,role,workers):
    require(not os.environ.get("SLURM_JOB_GPUS") and 0<workers<=int(os.environ["SLURM_CPUS_PER_TASK"]),
            "Use an allocated CPU worker count")
    settings=runs/"option-b-capture-v2/settings.json"
    require(sha(settings)==SETTINGS_SHA,"Changed simulator configuration")
    cfg=json.loads(settings.read_text())["config"]
    d,items=plan(runs,role)
    source=runs/SOURCES[role][0]
    jobs=[(cfg,source,out,e,idx,d["arm"][idx[:,0]]) for e,idx in items]
    out.mkdir(exist_ok=False)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=list(pool.map(worker,jobs))
    require(all(sha(out/e["file"])==e["sha"] for e in rows),"Changed movement responses")
    report=dict(**identity(role),rows=rows,job=os.environ["SLURM_JOB_ID"])
    (out/"complete.json").write_text(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+"\n")


def load(runs,role,columns):
    """Only expose requested positions. Target observations never enter the early policy."""
    folder=runs/f"selective-{role}-v1"
    info=json.loads((folder/"complete.json").read_text())
    rows=info.pop("rows")
    info.pop("job")
    require(info==identity(role),"Changed measurement protocol")
    d,items=plan(runs,role)
    n,h=d["schedule"].shape
    require(len(columns)==len(set(columns)) and 0<=min(columns)<=max(columns)<h,"Invalid windows")
    u=np.full((n,len(columns),LENGTH+1,7),np.nan)
    y=np.full_like(u,np.nan)
    flags=np.zeros((n,len(columns),3),bool)
    seen=np.zeros((n,len(columns)),int)
    for (entry,idx),record in zip(items,rows,strict=True):
        if not np.isin(idx[:,1],columns).any():
            continue
        path=folder/entry["file"]
        require(path.parent==folder and entry["sha"]==record["source"] and path.name==record["file"]
                and sha(path)==record["sha"] and len(idx)==record["count"] and record["scene"]==entry["scene"]
                and record["task"]==entry["task"],"Changed measurements")
        with np.load(path,allow_pickle=False) as data:
            np.testing.assert_array_equal(data["index"],idx)
            a,b,c=data["commands"],data["sensors"],data["flags"]
            for k,column in enumerate(columns):
                which=np.where(idx[:,1]==column)[0]
                arms=idx[which,0]
                u[arms,k]=a[which]
                y[arms,k]=b[which]
                flags[arms,k]=c[which]
                seen[arms,k]+=1
    require(np.all(seen==1) and np.isfinite(u).all() and np.isfinite(y).all(),"Missing observed inputs")
    return u,y,flags


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("runs",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("role",choices=ROLES)
    p.add_argument("--workers",type=int,required=True)
    run(**vars(p.parse_args()))
