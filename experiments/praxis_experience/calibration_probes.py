"""Collect physical measurements from candidate calibration motions.

Each motion starts from the same reset state and lasts 36 control ticks.
The first 18 commands come from a recorded Praxis proposal or a smooth
experimental move. The hand then holds the final target for 18 ticks.
Read only the final two horizontal hand coordinates for each interaction.
Keep a common observation noise draw across candidates at the same trial.
The complete bank is an offline resource. A policy sees only its own
selected measurements before encountering the evaluation objective.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from calibration_map import R0,HOME,FAMILIES,regime,transmit
from surface_analysis import sha
from grip_replay import initial_state

# Horizontal coordinates in mm relative to home, and wrist yaw in degrees.
POSES=((0,0,0),(220,0,0),(80,-175,0),(80,175,0),(0,0,-45),(0,0,45),
       (175,-125,-35),(175,125,35),(175,-125,35),(175,125,-35))
SOURCES=("peg_in_hole_6mm","stack_three_blocks")
SETS={"smoke":(11800,),"develop":tuple(range(11810,11842)),
      "test":tuple(range(11900,11932))}
GRADE=.7
LENGTH=18
HOLD=18
BODY=np.eye(3)
BODY[:2,:2]=R0
BODY[2,2]=-1.


def free_pose(dx,dy,yaw):
    t=np.arange(LENGTH)/(LENGTH-1.)
    r=10*t**3-15*t**4+6*t**5
    rot=np.einsum("nij,jk->nik",Rotation.from_euler("z",yaw*r[:,None],degrees=True).as_matrix(),BODY)
    p=HOME+.001*r[:,None]*np.asarray([dx,dy])
    z=.4899413-r*.12
    return np.column_stack([p,z,rot.reshape(len(r),-1),np.zeros(len(r))])


def name_for(seed,mode):
    i=SETS[mode].index(seed)
    return SOURCES[i%2],dict(smoke=2000,develop=2100,test=2200)[mode]+((i//2)%(16 if mode=="develop" else 8))


def bank(tapes,seed,mode):
    task,scene=name_for(seed,mode)
    with np.load(tapes/f"{task}-{scene}.npz",allow_pickle=False) as f:
        assert int(f["length"][0])>=LENGTH
        proposal=np.column_stack([f["pose"][:LENGTH],f["grip"][:LENGTH]])
        src=str(f["original_sha"])
    candidates=np.stack([proposal]+[free_pose(*pose) for pose in POSES])
    if candidates[:,:,2].min()<.255:raise ValueError("Clearance check failed")
    commands=np.concatenate([candidates,np.repeat(candidates[:,-1:],HOLD,axis=1)],axis=1)
    return (task,scene),commands,src


def noise(seed,std_mm=GRADE):
    return np.random.default_rng([179203,seed]).normal(0.,std_mm,size=(3,2))


def simulate(env,scene,u,beta,radial,initial):
    env.reset(scene)
    np.testing.assert_array_equal(initial_state(env),initial)
    trial=transmit(u[:,:12],beta,radial)
    pos=[]
    for row,grip in zip(trial,u[:,12],strict=True):
        state=env.step(row,float(grip))
        pos.append(state.ee_pose[:3])
    d=env.summary()
    flags=np.array([d["ik_misses"],d["bad_rows"],int(d["object_off_table"])])
    return np.stack(pos),flags


def one(job):
    from praxis_sim.config import from_dict,SimConfig
    from praxis_sim.env import SimEnv
    seed,mode,config,tapes,out=job
    (task,scene),moves,original=bank(tapes,seed,mode)
    c=from_dict(SimConfig,config)
    c.task.name=task
    c.scene.assets_dir=os.environ["PRAXIS_SIM_CACHE"]
    cfg=c.env_config()
    cfg.render=False
    trajectories=[];checks=[]
    with SimEnv(cfg) as env:
        env.reset(scene)
        initial=initial_state(env)
        for key in FAMILIES:
            b,rad=regime(seed,key)
            results=[simulate(env,scene,x,b,rad,initial) for x in moves]
            trajectories.append([r[0] for r in results])
            checks.append([r[1] for r in results])
    trace=np.stack(trajectories)
    flags=np.stack(checks)
    assert np.isfinite(trace).all()
    records=1000.*(trace[:,:,-1,:2]-moves[None,:,-1,:2])
    final=out/f"probe-{seed}.npz"
    if final.exists():raise FileExistsError(final)
    with final.with_suffix(".partial").open("wb") as f:
        np.savez_compressed(f,seed=seed,mode=mode,task=task,scene=scene,source=original,
            code=sha(Path(__file__)),map_sha=sha(Path(__file__).with_name("calibration_map.py")),
            families=FAMILIES,initial=hashlib.sha256(initial.tobytes()).hexdigest(),
            motion=moves,hand=trace,flags=flags,noise=noise(seed),residual=records)
    final.with_suffix(".partial").replace(final)
    return seed,task,scene,len(FAMILIES)*len(moves),int(flags.sum()),float(np.abs(records[0]).max())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("settings",type=Path)
    p.add_argument("tapes",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--mode",choices=SETS,default="smoke")
    p.add_argument("--workers",type=int,default=2)
    a=p.parse_args()
    cfg=json.loads(a.settings.read_text())["config"]
    a.out.mkdir(parents=True,exist_ok=True)
    tasks=[(seed,a.mode,cfg,a.tapes,a.out) for seed in SETS[a.mode] if not (a.out/f"probe-{seed}.npz").exists()]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for row in pool.map(one,tasks):print(*row,flush=True)


if __name__=="__main__":main()
