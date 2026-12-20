"""Execute generated movements from the same physical state on a CPU node."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import numpy as np

import praxis_factorial as native
from local_branches import snap,restore

SETTINGS="63ec5385a80a2e2e55dd72e6dce0ff0a9b05e077c8ced0c17461ecaa9f6012ea"
READ=("positions","pinch","grip","success","failed","ik","bad_row","button_depth")
H=15


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def replay(env,scene,src,plan):
    if not np.isfinite(plan["paths"]).all():
        raise ValueError("Nonfinite generated path")
    names=native.names_for(env)
    np.testing.assert_array_equal(src["objects"],names)
    body=[env.model.body(v).id for v in names]
    np.testing.assert_array_equal(src["cells"],native.CELLS)
    pairs=plan["pair"]
    np.testing.assert_array_equal(pairs,[[0,2],[1,3],[0,1],[2,3]])
    x=src["commands"]
    if x.shape!=(5,24,13) or len(src["prefix"]) not in (69,93):
        raise ValueError("Incomplete prior state")
    y=plan["paths"]
    if y.shape!=(4,len(plan["methods"]),H,13) or plan["methods"][0]!="repeat":
        raise ValueError("Unexpected study layout")
    reference=x[pairs[:,0],:H]
    np.testing.assert_array_equal(y[:,0],reference)
    np.testing.assert_array_equal(y[:,:,0],np.broadcast_to(reference[:,None,0],y[:,:,0].shape))
    np.testing.assert_array_equal(y[:,:,:,3:12],np.broadcast_to(reference[:,None,:,3:12],y[:,:,:,3:12].shape))
    if (np.max(np.linalg.norm(y[...,:3]-reference[:,None,:,:3],axis=-1))>.017001 or
            np.max(abs(np.clip(y[...,12],0.,1.)-np.clip(reference[:,None,:,12],0.,1.)))>.320001):
        raise ValueError("Generated movement exceeded the planned limit")
    for i,cmd in enumerate(x):
        verify,final=native.replay(env,scene,src["prefix"],src["initial"],cmd)
        for k in READ:
            np.testing.assert_array_equal(verify[k],src[k][i])
        if native.digest(final)!=src["final"][i]:
            raise ValueError("Original movement drift")
    env.reset(scene)
    for u in src["prefix"]:
        env.step(u[:12],float(u[12]))
    np.testing.assert_array_equal(native.state(env),src["initial"])
    origin=snap(env)
    def perform(path):
        restore(env,origin)
        np.testing.assert_array_equal(native.state(env),src["initial"])
        values=[]
        for u in path:
            env.step(u[:12],float(u[12]))
            values.append((env.data.xpos[body].copy(),env.arm.pinch().copy(),env.arm.grip(),
                           env.task.status.success,env.task.status.failed,env.arm.ik_misses,
                           env.arm.bad_rows,env.task.depth(env.data) if env.task.name=="press_button" else 0.))
        return {k:np.stack(v) for k,v in zip(READ,zip(*values,strict=True),strict=True)}
    rows=[]
    for i,(a,_) in enumerate(pairs):
        decisions=[perform(cmd) for cmd in y[i]]
        for k in READ:
            np.testing.assert_array_equal(decisions[0][k],src[k][a,1:H+1])
        rows.append(decisions)
    out={k:np.stack([np.stack([s[k] for s in row]) for row in rows]) for k in READ}
    if any(not np.isfinite(v).all() for v in out.values()):
        raise ValueError("Nonfinite outcomes")
    out["initial_flags"]=np.array([origin[3],origin[4]])
    return out


def job(args):
    from praxis_sim.config import SimConfig,from_dict
    from praxis_sim.env import SimEnv
    config,source,instruction,output,identity=args
    if shutil.disk_usage(output.parent).free<3*1024**3:
        raise OSError("Insufficient available storage")
    key=sha(source)
    requested=sha(instruction)
    implementation=sha(__file__)
    compare=dict(spec=identity,source=key,requested=requested,script=implementation)
    if output.exists():
        with np.load(output,allow_pickle=False) as f:
            if any(str(f[k])!=v for k,v in compare.items()):
                raise ValueError("Mismatched result")
        return output.name,"cached"
    with np.load(instruction,allow_pickle=False) as f:
        if str(f["source"])!=key or str(f["spec"])!=identity:
            raise ValueError("Plan mismatch")
        plan=dict(f)
    with np.load(source,allow_pickle=False) as f:
        meta=json.loads(str(f["metadata"]))
        src={k:f[k] for k in READ+("objects","initial","final","commands","prefix","cells")}
    task,scene,call=[meta[k] for k in ("task","scene","call")]
    if (task not in native.task_order() or scene not in native.SEEDS or call not in native.CALLS or
            source.name!=f"{task}-{scene}-{call}.npz" or native.digest(src["initial"])!=meta["initial"]):
        raise ValueError("Unexpected episode")
    cfg=from_dict(SimConfig,config)
    cfg.scene.assets_dir=os.environ["PRAXIS_SIM_CACHE"]
    cfg.task.name=task
    settings=cfg.env_config()
    settings.render=False
    with SimEnv(settings) as env:
        out=replay(env,scene,src,plan)
        if meta["prompt"]!=env.prompt:
            raise ValueError("Different task instruction")
    code=os.environ.get("SLURM_JOB_ID","local")
    temp=output.with_suffix("."+code+".partial")
    with temp.open("xb") as f:
        np.savez_compressed(f,**out,**compare,methods=plan["methods"],pair=plan["pair"],
            task=task,scene=scene,call=call,job=code,verified=True)
    temp.replace(output)
    return output.name,out["positions"].shape


def run(settings,source,requests,dest,workers):
    if sha(settings)!=SETTINGS or os.environ.get("SLURM_JOB_GPUS"):
        raise ValueError("Use the CPU simulator with the recorded settings")
    if not 1<=workers<=int(os.environ.get("SLURM_CPUS_PER_TASK",workers)):
        raise ValueError("Check allocation")
    config=json.loads(settings.read_text())["config"]
    dest.mkdir(exist_ok=True,parents=True)
    study=requests/"protocol.json"
    if json.loads(study.read_text())["code"]["retarget_sim.py"]!=sha(__file__):
        raise ValueError("Wrong simulator script")
    identity=sha(study)
    jobs=[(config,source/f.name,f,dest/f.name,identity) for f in sorted(requests.glob("*.npz"))]
    if not jobs:
        raise ValueError("Missing generated commands")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(job,jobs):
            print(*row,flush=True)
    print("Verified",len(jobs),identity,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("settings","source","requests","dest"):
        ap.add_argument(name,type=Path)
    ap.add_argument("--workers",type=int,default=2)
    a=ap.parse_args()
    run(a.settings,a.source,a.requests,a.dest,a.workers)
