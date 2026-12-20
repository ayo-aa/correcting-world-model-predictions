"""Evaluate a previously frozen correction on complete scripted task episodes.

The separate H100 replay mode follows recorded commands up to their original
stopping time. No test observations change those command tapes. The only
intervention is a calibrated inverse map before command transmission.
Use the oracle to check the maximum feasible restoration of the nominal
commands. The oracle receives the true mechanism and applies the same cap.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import numpy as np

from calibration_map import regime,FAMILIES,residual,inverse,transmit,LIMIT
from grip_replay import initial_state
from suite_actuators import tasks,nominal

HASHES=("f053d7eb7deaf50b0c7cdb6319678a4aefb8c5f634b477201883e2c49f5f75f6",
        "21d08ed02e9419b13e527127d7ee7012ad2d9ce5355c34290615e1a8c7e37d95")
SPEC="fccf332faf6e17dbf0228565cb9f2a25d11dc244a642d1dec670f63659dae2a8"
SOURCES=("peg_in_hole_6mm","stack_three_blocks")
FIELDS=("success","first","failure","ik","invalid","n","predict_mm","execute_mm","hand_mm",
        "max_execute_mm","change_mm","clips","final_hand_mm","interactions")
ADDITIONAL=("anchor_active","three_active")
BANK_HASH="080da408d51a8f82138612644da4c9deb26d1264b9bc2f7ed8f730f2c2aae7c1"
EXTRA=tuple(k+"_21" for k in ADDITIONAL)
PROGRAMS=("calibration_map.py","calibration_rollout.py","grip_replay.py","suite_actuators.py")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def code():
    return {k:sha(Path(__file__).with_name(k)) for k in PROGRAMS}


@lru_cache(maxsize=1)
def load(folder):
    records=[]
    for order,digest in zip((11,21),HASHES,strict=True):
        name=folder/f"memory-{order}.npz"
        if sha(name)!=digest:raise ValueError("Memory file changed")
        with np.load(name,allow_pickle=False) as f:
            if str(f["spec"])!=SPEC or int(f["order"])!=order:raise ValueError("Protocol mismatch")
            records.append({k:f[k] for k in f.files})
    a,b=records
    for k in ("methods","settings","targets","families","sources"):
        np.testing.assert_array_equal(a[k],b[k])
    np.testing.assert_array_equal(a["families"],FAMILIES)
    methods=list(map(str,a["methods"]))
    ix=[methods.index(key) for key in ADDITIONAL]
    for k in ("beta","probes"):
        for i,v in enumerate(methods):
            if v not in ADDITIONAL:np.testing.assert_array_equal(a[k][:,:,i],b[k][:,:,i])
        a[k]=np.concatenate([a[k],b[k][:,:,ix]],axis=2)
    a["methods"]=tuple(methods)+EXTRA
    assert np.isfinite(a["beta"]).all()
    assert a["beta"].shape==(32,6,len(a["methods"]),6)
    return a


@lru_cache(maxsize=1)
def with_options(folder,name):
    original=load(folder)
    if name is None:return original
    if sha(name)!=BANK_HASH:raise ValueError("Changed alternate movement bank")
    result=original.copy()
    with np.load(name,allow_pickle=False) as other:
        if str(other["spec"])!=SPEC:raise ValueError("Changed calibration protocol")
        for k in ("families","settings"):
            np.testing.assert_array_equal(original[k],other[k])
        for k in ("beta","probes"):
            result[k]=np.concatenate([original[k],other[k]],axis=2)
        options=tuple(map(str,other["methods"]))
        if options!=tuple(f"option_{i}" for i in range(1,11))+("ordinary",):
            raise ValueError("Incorrect option order")
        result["methods"]=original["methods"]+options
        result["context"]=other["context"]
    assert np.isfinite(result["beta"]).all()
    return result


def units(mode,targets,smoke=False):
    if smoke:
        if mode=="scripted":return [(0,"lift_cube",12110),(1,"stack_small_block",12111)]
        return [(0,SOURCES[1],2000),(1,SOURCES[0],2001)]
    if mode=="scripted":
        return [(i,t,int(s)) for i,s in enumerate(targets) for t in tasks()]
    assert mode=="recorded"
    result=[]
    for i in range(len(targets)):
        # The source task alternates and the source scene changes every pair.
        omit=2200+(i//2)%8
        for scene in range(2200,2208):
            if scene!=omit:result.append((i,SOURCES[1-(i%2)],scene))
    assert len(result)==224
    return result


def filename(i,task,scene):
    return f"{i:02d}-{task}-{scene}.npz"


def episode(env,mode,task,scene,tapes,cfg):
    """Capture a complete nominal trajectory without any calibration error."""
    if mode=="scripted":
        start,raw,trace,base=nominal(env,scene,cfg["policy"]["scripted"])
        return start,raw,dict(full=trace),base["success"],"ScriptedPick"
    with np.load(tapes/f"{task}-{scene}.npz",allow_pickle=False) as f:
        info=json.loads(str(f["info"]))
        assert info["scene"]==scene and info["task"]==task and info["passed"]
        assert info["digest"]==str(f["original_sha"])
        n=int(f["length"].sum())
        assert n==len(f["qpos"])-1==info["ticks"]
        ref={k:f[k] for k in ("qpos","qvel","hand")}
        raw=np.column_stack([f["pose"][:n],f["grip"][:n]])
        env.reset(scene)
        assert env.prompt==str(f["prompt"])
        start=initial_state(env)
        return start,raw,ref,info["success"],info["digest"]


def simulate(env,scene,start,poses,grip,ref=None):
    env.reset(scene)
    np.testing.assert_array_equal(initial_state(env),start)
    hand=np.empty((len(grip),3),dtype="f4")
    for i,(u,g) in enumerate(zip(poses,grip,strict=True)):
        obs=env.step(u,float(g))
        hand[i]=obs.ee_pose[:3]
        if ref is not None:
            if "full" in ref:np.testing.assert_array_equal(initial_state(env),ref["full"][i])
            else:
                np.testing.assert_array_equal(env.data.qpos,ref["qpos"][i+1])
                np.testing.assert_array_equal(env.data.qvel,ref["qvel"][i+1])
                np.testing.assert_array_equal(obs.ee_pose,ref["hand"][i+1])
    r=env.summary()
    assert r["ticks"]==len(grip)
    return [int(r["success"]),r["success_tick"] or -1,int(r["object_off_table"]),
            r["ik_misses"],r["bad_rows"],r["ticks"]],hand


def command(u,b,radial,estimate,oracle):
    """Place the correction before the unknown transmission error."""
    known=radial and oracle
    pred=residual(u,estimate,known)
    expect=residual(u,b,radial)
    target=inverse(u,estimate,radial=known)
    actual=transmit(target,b,radial)
    np.testing.assert_array_equal(u[:,2:],actual[:,2:])
    correction=1000.*np.linalg.norm(u[:,:2]-target[:,:2],axis=-1)
    assert correction.max()<=LIMIT+1.e-7
    error=1000.*np.linalg.norm(u[:,:2]-actual[:,:2],axis=-1)
    if oracle and error.max()<1.e-8:
        # Avoid roundoff divergence from the exact nominal trajectory.
        actual=u.copy()
        error.fill(0.)
    return actual,[np.linalg.norm(pred-expect,axis=-1).mean(),error.mean(),error.max(),
                   correction.mean(),int(np.sum(correction>=LIMIT-1.e-8))]


def one(job):
    from praxis_sim.config import from_dict,SimConfig
    from praxis_sim.env import SimEnv
    folder,mode,config,tapes,out,i,task,scene,smoke,options=job
    if shutil.disk_usage(out).free<8*1024**3:raise OSError("Shared storage reserve")
    at=time.monotonic()
    memory=with_options(folder,options)
    methods=memory["methods"]
    seed=int(memory["settings"][i])
    c=from_dict(SimConfig,config)
    c.task.name=task
    c.scene.assets_dir=os.environ["PRAXIS_SIM_CACHE"]
    cfg=c.env_config()
    cfg.render=False
    with SimEnv(cfg) as env:
        start,raw,ref,nominal_success,original=episode(env,mode,task,scene,tapes,config)
        poses=raw[:,:12].astype(float)
        grip=raw[:,-1]
        baseline,hand=simulate(env,scene,start,poses,grip,ref)
        assert baseline[0]==int(nominal_success)
        def key(q):return hashlib.sha256(q.tobytes()).digest()
        cache={key(poses):(baseline,hand)}
        values=np.empty((len(FAMILIES),len(methods),len(FIELDS)))
        reuse=np.empty(values.shape[:2],dtype=np.int32)
        for j,name in enumerate(FAMILIES):
            sampled,radial=regime(seed,name)
            b=memory["beta"][i,j,methods.index("oracle")]
            # Use the same sampled coefficients on macOS and Linux. The
            # trigonometric library can round a last bit differently.
            np.testing.assert_allclose(b,sampled,atol=1.e-12,rtol=0.)
            for m,method in enumerate(methods):
                beta=memory["beta"][i,j,m]
                if method=="oracle":np.testing.assert_array_equal(beta,b)
                u,(predict,executed,largest,change,clips)=command(poses,b,radial,beta,method=="oracle")
                h=key(u)
                if h not in cache:
                    cache[h]=simulate(env,scene,start,u,grip)
                r,observed=cache[h]
                delta=1000.*np.linalg.norm(observed.astype(float)-hand,axis=-1)
                n=int(np.sum(memory["probes"][i,j,m]>=0))
                values[j,m]=[*r,predict,executed,delta.mean(),largest,change,clips,delta[-1],n]
                reuse[j,m]=list(cache).index(h)
    np.testing.assert_array_equal(values[0,methods.index("raw"),:6],baseline)
    assert np.isfinite(values).all()
    final=out/filename(i,task,scene)
    if final.exists():raise FileExistsError(final)
    with final.with_suffix(".partial").open("wb") as f:
        np.savez_compressed(f,values=values,fields=FIELDS,methods=methods,families=FAMILIES,verified=True,
            source=original,mode=mode,setting=seed,index=i,task=task,scene=scene,poses=key(poses).hex(),
            nominal=baseline,reuse=reuse,raw_sha=hashlib.sha256(raw.tobytes()).hexdigest(),
            spec=SPEC,memory=HASHES,code=json.dumps(code(),sort_keys=True),smoke=smoke,
            bank=BANK_HASH if options else "")
    final.with_suffix(".partial").replace(final)
    return i,task,scene,len(poses),len(cache),round(time.monotonic()-at,2)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("settings",type=Path)
    p.add_argument("tapes",type=Path)
    p.add_argument("memory",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--mode",choices=("recorded","scripted"),required=True)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--options",type=Path)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--start",type=int,default=0)
    p.add_argument("--stride",type=int,default=1)
    a=p.parse_args()
    assert 0<=a.start<a.stride and a.workers>0
    a.out.mkdir(exist_ok=True,parents=True)
    data=with_options(a.memory,a.options)
    config=json.loads(a.settings.read_text())["config"]
    jobs=units(a.mode,data["targets"],a.smoke)[a.start::a.stride]
    todo=[(a.memory,a.mode,config,a.tapes,a.out,*job,a.smoke,a.options)
          for job in jobs if not (a.out/filename(*job)).exists()]
    print(a.mode,"blocks",len(todo),"of",len(jobs),"with",a.workers,"workers",flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for i,res in enumerate(pool.map(one,todo)):
            print(i+1,*res,flush=True)
    print("Completed",len(todo),flush=True)


if __name__=="__main__":main()
