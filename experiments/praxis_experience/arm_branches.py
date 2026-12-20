"""Counterfactual arm motion at the exact states recorded on the H100.

For each state the original proposal and two diagonal moves are possible
one-trial probes. The eight test moves are never probes. They change one
translation axis or advance/delay the arm relative to the gripper. Every
trial restarts in the same physical state. A diagnostic change in the arm
channel holds its first command for extra ticks. Pad friction is independent.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil
import time
import numpy as np

from local_branches import HORIZONS, snap, restore

# Model fitting crosses three friction coefficients and three command delays.
# Intermediate levels appear only at evaluation time.
FIT=tuple(itertools.product((.50,1.,1.50),(0,2,4)))
NOVEL=tuple(itertools.product((.65,1.25),(1,3)))
WORLDS=FIT+NOVEL
BASE=WORLDS.index((1.,0))
PROBES=("original","diagonal_out","diagonal_back")
QUERY=("x+","x-","y+","y-","z+","z-","early","late")
MOVES=PROBES+QUERY
RADIUS=.012
DURATION=6
PHASE=2
TICKS=max(HORIZONS)
DIAGONAL=np.array([1.,-1.,1.])/np.sqrt(3.)
DIRECTIONS=np.vstack([np.zeros(3),DIAGONAL,-DIAGONAL,
        np.repeat(np.eye(3),2,axis=0)*np.tile([[1.],[-1.]],(3,1)),np.zeros((2,3))])
SHIFT=np.array([0]*9+[PHASE,-PHASE])


def perturb(poses):
    """Generate command variants before applying the unknown hardware delay.

    The clock adjustment picks rows of the unexecuted proposal. All orientation
    matrices stay on the original path. All 11 moves start with the same row.
    """
    assert poses.ndim==2 and poses.shape[1]==12 and len(poses)>=TICKS+PHASE
    assert np.issubdtype(poses.dtype,np.floating) and np.isfinite(poses).all()
    t=np.arange(TICKS)
    u=np.minimum(1.,t/DURATION)
    ramp=10*u**3-15*u**4+6*u**5
    phase=np.rint(SHIFT[:,None]*ramp[None]).astype(int)
    ids=t[None]+phase
    assert ids.min()==0 and np.all(np.diff(ids,axis=1)>=0)
    out=poses[ids].copy()
    out[:,:,:3]+=RADIUS*DIRECTIONS[:,None]*ramp[None,:,None]
    np.testing.assert_array_equal(out[0],poses[:TICKS])
    np.testing.assert_array_equal(out[:,0],np.tile(poses[0],(len(out),1)))
    return out


def transmit(arm,delay):
    """Delay only the arm once at the beginning of the requested chunk."""
    assert 0<=delay<arm.shape[-2] and int(delay)==delay
    ids=np.maximum(np.arange(arm.shape[-2])-int(delay),0)
    return np.take(arm,ids,axis=-2)


def verify_frame(env,tape,t,body):
    np.testing.assert_array_equal(tape["qpos"][t],env.data.qpos)
    np.testing.assert_array_equal(tape["qvel"][t],env.data.qvel)
    np.testing.assert_array_equal(tape["object_xyz"][t,:len(body)],env.data.xpos[body])


def run(job):
    from praxis_sim.config import from_dict,SimConfig
    from praxis_sim.env import SimEnv
    source,cfg,out,smoke=job
    if shutil.disk_usage(out).free<3*1024**3:raise OSError("Shared storage reserve")
    with np.load(source,allow_pickle=False) as f:
        tape={k:f[k] for k in f.files}
    m=json.loads(str(tape["info"]))
    assert m["passed"] and m["digest"]==str(tape["original_sha"])
    cfg=from_dict(SimConfig,cfg)
    cfg.task.name=m["task"]
    cfg.scene.assets_dir=os.environ["PRAXIS_SIM_CACHE"]
    params=cfg.env_config()
    params.render=False
    start=time.monotonic()
    worlds=WORLDS if not smoke else ((1.,0),(.65,3))
    names=[name for name in m["names"] if name!="board"]
    assert names==m["names"][:len(names)]
    with SimEnv(params) as env:
        env.reset(m["scene"])
        assert env.prompt==str(tape["prompt"])
        body=[env.model.body(n).id for n in names]
        obj=[env.model.geom(n).id for n in names]
        pads=sorted(env.task._pad_ids)
        assert len(pads)==4 and min(env.model.geom_priority[pads])>max(env.model.geom_priority[obj])
        base=env.model.geom_friction[pads,0].copy()
        table=[]
        for k,(tick,length,proposed) in enumerate(zip(tape["start"],tape["length"],tape["proposed"],strict=True)):
            assert env.tick_count==tick
            pose=tape["pose"][tick:tick+proposed]
            grip=tape["grip"][tick:tick+proposed].reshape(-1)
            assert len(pose)==proposed and len(grip)==proposed
            verify_frame(env,tape,tick,body)
            if length>TICKS and (not smoke or k in (0,3,4,5)):
                ref=snap(env)
                actions=perturb(pose)
                by_delay={d:transmit(actions,d) for d in set(j for _,j in worlds)}
                shape=(len(worlds),len(MOVES),len(HORIZONS))
                positions=np.empty((*shape,len(body),3),"f4")
                hand=np.empty((*shape,4),"f4")
                hit=np.zeros(shape,bool)
                flags=np.zeros((*shape[:2],3),bool)
                for w,(friction,delay) in enumerate(worlds):
                    env.model.geom_friction[pads,0]=base*friction
                    for a,arm in enumerate(by_delay[delay]):
                        restore(env,ref)
                        check=(friction==1 and delay==0 and a==0)
                        for t,u in enumerate(arm,1):
                            obs=env.step(u,float(grip[t-1]))
                            if check:verify_frame(env,tape,tick+t,body)
                            if t in HORIZONS:
                                h=HORIZONS.index(t)
                                positions[w,a,h]=env.data.xpos[body]
                                hand[w,a,h,:3]=obs.ee_pose[:3]
                                hand[w,a,h,3]=obs.grip
                                hit[w,a,h]=obs.status.success
                        flags[w,a]=env.task.status.failed,env.arm.ik_misses>ref[3],env.arm.bad_rows>ref[4]
                assert np.isfinite(hand).all() and np.isfinite(positions).all()
                table.append((k,int(tape["seed"][k]),tick,hashlib.sha256(ref[0].tobytes()).hexdigest(),
                   positions,hand,hit,flags))
                env.model.geom_friction[pads,0]=base
                restore(env,ref)
            for j in range(length):
                env.step(pose[j],float(grip[j]))
                verify_frame(env,tape,tick+j+1,body)
            if smoke and k==5:break
        if not smoke:
            assert env.tick_count==m["ticks"] and len(table)==m["eligible"]
            assert bool(env.summary()["success"])==bool(m["success"])
    columns=("call","sampler","tick","start_sha","positions","sensor","success","flags")
    data={n:np.stack(v) for n,v in zip(columns,zip(*table),strict=True)}
    final=out/source.name
    if final.exists():raise FileExistsError(final)
    with final.with_suffix(".partial").open("wb") as fp:
        np.savez_compressed(fp,**data,objects=names,moves=MOVES,worlds=worlds,horizons=HORIZONS,
            task=m["task"],scene=m["scene"],split=m["split"],original_sha=m["digest"],
            source_job=m["job"],nominal_bitwise=True,code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    final.with_suffix(".partial").replace(final)
    return source.stem,len(table),len(table)*len(worlds)*len(MOVES),int(data["flags"].sum()),round(time.monotonic()-start,2)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("settings",type=Path)
    parser.add_argument("tapes",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--workers",type=int,default=12)
    parser.add_argument("--smoke",action="store_true")
    a=parser.parse_args()
    metadata=json.loads(a.settings.read_text())
    a.out.mkdir(exist_ok=True,parents=True)
    sources=[a.tapes/(x["task"]+"-"+str(x["seed"])+".npz") for x in metadata["cases"]]
    assert len(set(sources))==88
    if a.smoke:sources=sources[:2]
    assert all(p.is_file() for p in sources)
    jobs=[(p,metadata["config"],a.out,a.smoke) for p in sources if not (a.out/p.name).exists()]
    print("Processing",len(jobs),"tapes",a.workers,"workers",flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for i,record in enumerate(pool.map(run,jobs),1):print(i,*record,flush=True)
    print("Finished",len(jobs),"tapes",flush=True)


if __name__=="__main__":main()
