"""Paired memory histories and new arm query windows, without outcome labels."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from argparse import ArgumentParser
from pathlib import Path
import json
import math
import os
import numpy as np

from joint_stream import observe, SETTINGS_SHA, sha
from joint_response import require
from response_design import GROUPS

HERE=Path(__file__).resolve().parent
SOURCE="critic-scenes-a6-v1"
SRC="f82a980f7ded3e7bc22e0e0878ebfcced70b5a463313d2c9216265a0ad6a729f"
PANEL="a434b90f47b3f9ff53d840adea23529b0f6604fb20b52813af2c3de671445380"
FILES=("bounded_stream.py","BOUNDED_RECALL.md","joint_stream.py","joint_response.py","contact_panel.py",
       "collect_response.py","response_design.py")
BLOCKS,WRITES,SLOTS,SEED=648,20,8,87642013
CONDITIONS=("exact",)*6+("drift",)*2+("unrelated","recent","ordinary")
Q=len(CONDITIONS)


def convert(z,kind):
    """Map standard normal coordinates to the chosen motor family's uniform parameters."""
    cdf=np.fromiter((.5*math.erfc(-float(v)/math.sqrt(2.)) for v in z.ravel()),dtype=np.float64).reshape(z.shape)
    theta=np.empty_like(cdf)
    theta[...,0,:]=(cdf[...,0,:]-.5)*.024
    theta[...,1,:]=cdf[...,1,:]-.40
    theta[kind==0,1,:]=0.
    theta[kind==1,0,:]=0.
    return theta


def design(blocks=BLOCKS):
    """Produce two paired histories, storing the two replacement measurements separately."""
    require(blocks>0 and blocks%108==0,"Use a multiple of 108 independent histories")
    rng=np.random.default_rng(SEED)
    # Visitors 0..3 occur twice within the first 12. Visitors 4,5 return in the last eight.
    order=np.empty((blocks,WRITES),int)
    practice=np.empty_like(order)
    for b in range(blocks):
        order[b,:12]=rng.permutation([0,1,2,3,4,5,6,7,0,1,2,3])
        order[b,12:]=rng.permutation([4,5,8,9,10,11,12,13])
        task=rng.integers(2,size=14)
        for t,key in enumerate(order[b]):
            practice[b,t]=task[key]*12+rng.integers(12)
            task[key]=1-task[key]
    target=rng.integers(4,size=blocks)
    recent=rng.integers(4,6,size=blocks)
    pos=np.where(order==target[:,None])[1].reshape(blocks,2)
    opening=np.arange(blocks)
    # 14 and 15 are respectively the matched-family replacement and a wholly new arm.
    family=rng.integers(4,size=(blocks,16))
    family[:,14]=family[opening,target]
    z=rng.standard_normal((blocks,16,2,7))
    theta=convert(z,family)
    pair=np.column_stack((target,np.full(blocks,14,int)))
    near=.9*z[opening[:,None],pair]+math.sqrt(.19)*rng.standard_normal((blocks,2,2,7))
    drift=convert(near,family[opening[:,None],pair])
    support=np.concatenate((theta[opening[:,None],order],np.repeat(theta[:,14:15],2,1)),1)
    experience=np.concatenate((practice,np.take_along_axis(practice,pos,1)),1)
    # Use the same layout for A and B in each matched pair. Different task offsets
    # keep all nine task frequencies equal for every condition and both directions.
    start=rng.permutation(np.arange(blocks)%9)
    layout=np.empty((blocks,7),int)
    for g,shift in enumerate(rng.permutation(9)[:7]):
        task=(start+shift)%9
        for t in range(9):
            ids=np.flatnonzero(task==t)
            layout[ids,g]=12*t+rng.permutation(np.arange(len(ids))%12)
    goal=layout[:,[0,0,1,1,2,2,3,3,4,5,6]]
    query=np.concatenate([theta[opening[:,None],pair]]*3+[drift,theta[:,15:16],
                            theta[opening,recent][:,None],np.zeros((blocks,1,2,7))],axis=1)
    require(query.shape==(blocks,Q,2,7) and (pos<12).all(),"Query count or lag failed")
    require(np.all((experience[:,-2]//12)!=(experience[:,-1]//12)),"Missing practice task change")
    return dict(key=order,target=target,recent=recent,pos=pos,practice=experience,goal=goal,
                support=support,query=query,family=family)


def assignments(runs):
    design_table=design()
    archive=runs/SOURCE
    require(sha(archive/"complete.json")==SRC,"Unexpected source manifest")
    source=json.loads((archive/"complete.json").read_text())
    require(source["settings"]==SETTINGS_SHA,"Unexpected simulator configuration")
    jobs=[]
    for name,role,idx in (("write","calibrate","practice"),("query","fresh","goal")):
        rows=sorted([r for r in source["rows"] if r["role"]==role],key=lambda r:r["scene"])
        tasks=("lift_cube","cube_in_tray") if name=="write" else GROUPS["bowl"]+GROUPS["stack"]
        require(len(rows)==len(tasks)*12 and all(r["task"]==tasks[i//12] for i,r in enumerate(rows)),
                "Unexpected task layout order")
        jobs.extend((name,r,np.argwhere(design_table[idx]==i)) for i,r in enumerate(rows))
    return design_table,jobs


def collect(job):
    from praxis_sim.config import SimConfig,from_dict
    from praxis_sim.env import SimEnv
    from collect_response import snapshot
    from joint_stream import TICK,WINDOW
    cfg,runs,dest,name,entry,ids,theta=job
    path=runs/SOURCE/entry["file"]
    require(path.parent==runs/SOURCE and sha(path)==entry["sha"],"Source trajectory changed")
    # The manifest and the first 33 unmodified commands suffice for collection.
    with np.load(path,allow_pickle=False) as f:
        actions=f["original"][:TICK+WINDOW]
        np.testing.assert_array_equal(actions,f["physical"][:TICK+WINDOW])
        q,v=f["qpos"][TICK],f["qvel"][TICK]
    config=from_dict(SimConfig,cfg)
    config.task.name=entry["task"]
    config.scene.assets_dir=os.environ["PRAXIS_SIM_CACHE"]
    spec=config.env_config()
    spec.render=False
    with SimEnv(spec) as env:
        env.reset(entry["scene"])
        for row in actions[:TICK]:
            env.step(row[:12],float(row[12]))
        np.testing.assert_array_equal(q,env.data.qpos)
        np.testing.assert_array_equal(v,env.data.qvel)
        saved=snapshot(env)
        cmd,obs=map(np.stack,zip(*(observe(env,saved,actions[TICK:],p) for p in theta),strict=True))
        np.testing.assert_array_equal(cmd,np.broadcast_to(cmd[0],cmd.shape))
        np.testing.assert_array_equal(obs[:,0],np.broadcast_to(obs[0,0],obs[:,0].shape))
    record=dest/path.name
    with record.open("xb") as f:
        np.savez_compressed(f,ids=ids,command=cmd[0],observed=obs)
    print(name,entry["scene"],len(ids),flush=True)
    return dict(bank=name,file=path.name,sha=sha(record),source=entry["sha"],scene=entry["scene"],
                task=entry["task"],count=len(ids))


def run(runs,dest,workers):
    require(not os.environ.get("SLURM_JOB_GPUS") and 0<workers<=int(os.environ["SLURM_CPUS_PER_TASK"]),
            "Use a CPU allocation")
    config=runs/"option-b-capture-v2/settings.json"
    require(sha(config)==SETTINGS_SHA,"Changed simulator settings")
    cfg=json.loads(config.read_text())["config"]
    matrix,entries=assignments(runs)
    tasks=[]
    for name,entry,idx in entries:
        p=matrix["support" if name=="write" else "query"][tuple(idx.T)]
        tasks.append((cfg,runs,dest,name,entry,idx,p))
    dest.mkdir(exist_ok=False)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=list(pool.map(collect,tasks))
    require(len(rows)==132 and sum(r["count"] for r in rows)==BLOCKS*(WRITES+2+Q)
            and all(sha(dest/r["file"])==r["sha"] for r in rows),"Incomplete sensor stream")
    report=dict(format="bounded-stream-v1",source=SRC,settings=SETTINGS_SHA,rows=rows,seed=SEED,
                job=os.environ.get("SLURM_JOB_ID"),versions={k:sha(HERE/k) for k in FILES})
    (dest/"complete.json").write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("runs",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--workers",type=int,required=True)
    run(**vars(p.parse_args()))
