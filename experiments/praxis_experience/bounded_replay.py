"""Branch recorded plans after matched observation prefixes with optional causal refitting."""
from __future__ import annotations
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import numpy as np

import bounded_inputs as bi
import bounded_stream as ds
import joint_update
from joint_response import inverse,require,ZERO
from joint_gate import branch,KEYS
from drive_followup import _base
from drive_trials import replay,sha,HERE

METHODS=("original","local","learned","scales","local_fixed","learned_fixed","scales_fixed","wait","wait001")
DYNAMIC=("local","learned","scales")
WAIT=("original","wait","wait001")
SHARDS=4
VERSIONS=("bounded_replay.py","bounded_inputs.py","bounded_stream.py","joint_response.py","joint_update.py",
          "joint_gate.py","drive_followup.py","drive_trials.py","timing_replay.py","collect_response.py",
          "joint_prefix.py","joint_mixture.py","contact_panel.py","joint_stream.py")


class Edit:
    """The first action uses the same observations as the scored forecast.

    The thirteenth decision receives positions 0 through 12 and the twelve known
    past edits. It sees none of the future unedited observations from that query.
    """
    def __init__(self,method,theta,noise):
        self.start=12 if method in WAIT else 2
        self.early=theta.copy()
        self.update=method in DYNAMIC
        self.theta=theta.copy()
        self.noise=noise
        self.calls=0
        self.commands=[]
        self.measured=[]
        self.applied=[]
        self.updated=False

    def __call__(self,a,b,observed,ratio):
        t=self.calls
        if t<=12:
            self.commands.append(a)
            self.measured.append(observed+self.noise[t])
        if t==12 and self.update:
            self.theta=joint_update.infer(np.asarray([self.commands]),np.asarray([self.measured]),
                                          np.asarray([self.applied]),noise=.002,nodes=321)[0]
            self.updated=True
        c=inverse(self.theta,b-a,ratio) if t>=self.start else np.zeros(7)
        if t<12:
            self.applied.append(c.copy())
        self.calls+=1
        return c

    def validate(self,trace,u,z):
        k=self.start
        np.testing.assert_array_equal(trace[:k,1],u[1:k+1])
        np.testing.assert_array_equal(trace[:k,3],z[:k])
        np.testing.assert_array_equal(trace[:k,4],z[1:k+1])
        np.testing.assert_array_equal(trace[:k,2],np.zeros((k,7)))
        np.testing.assert_array_equal(trace[:12,2],self.applied)
        np.testing.assert_array_equal(trace[:12,3]+self.noise[:12],self.measured[:12])
        np.testing.assert_array_equal(trace[11,4]+self.noise[12],self.measured[12])
        require(len(trace)>=12 and self.updated==self.update and self.calls==len(trace)+15,
                "Incomplete observation or refit")
        if self.update:
            np.testing.assert_array_equal(trace[:12,0],self.commands[:12])
            np.testing.assert_array_equal(trace[11,1],self.commands[12])
        return np.stack((self.early,self.theta))


def options(method,histories,b,q):
    return histories[method.removesuffix("_fixed")][b,q]


def worker(job):
    from praxis_sim.config import SimConfig,from_dict
    from praxis_sim.env import SimEnv
    cfg,source,panel,sensor,record,out,index,arms,est,noise=job
    meta,u,q,v,z=replay._inputs(source,panel)
    require(meta["role"]=="fresh" and sha(source)==record["source"] and sha(sensor)==record["sha"]
            and meta["scene"]==record["scene"] and meta["task"]==record["task"]
            and len(u)>=33,"Changed scene")
    with np.load(sensor,allow_pickle=False) as f:
        np.testing.assert_array_equal(index,f["ids"])
        commands=f["command"]
        measured=f["observed"]
    c=from_dict(SimConfig,cfg)
    c.task.name=meta["task"]
    c.scene.assets_dir=os.environ["PRAXIS_SIM_CACHE"]
    spec=c.env_config()
    spec.render=False
    path=out/source.name
    if path.exists():
        with np.load(path,allow_pickle=False) as f:
            require(str(f["sensor"])==record["sha"] and tuple(f["methods"])==METHODS
                    and np.array_equal(f["ids"],index),"Invalid resume record")
            total=int(f["trials"])
    else:
        values=np.full((len(index),2,len(METHODS),len(KEYS)),np.nan)
        params=np.full((*values.shape[:3],2,2,7),np.nan)
        first=np.full((*values.shape[:3],12,7),np.nan,dtype=float)
        total=0
        with SimEnv(spec) as env:
            base=_base(env,meta,u,q,v,z,None)
            nominal=branch(env,base,ZERO,exact=True)[0]
            for i,p in enumerate(arms):
                cache={}
                for h in range(2):
                    for a,k in enumerate(METHODS):
                        theta=est[i,h,a]
                        key=(12 if k in WAIT else 2,k in DYNAMIC,tuple(theta.ravel()))
                        if key not in cache:
                            policy=Edit(k,theta,noise[i])
                            result,trace=branch(env,base,p,policy=policy)
                            fitted=policy.validate(trace,commands,measured[i])
                            if k=="original":
                                np.testing.assert_array_equal(trace[:,2],np.zeros_like(trace[:,2]))
                            cache[key]=(result,fitted,trace[:12,4].copy())
                        values[i,h,a],params[i,h,a],first[i,h,a]=cache[key]
                total+=len(cache)
        require(np.isfinite(values).all() and np.isfinite(params).all() and np.isfinite(first).all(),
                "Incomplete outcome matrix")
        temp=path.with_suffix(".partial")
        with temp.open("wb") as handle:
            np.savez_compressed(handle,scene=meta["scene"],task=meta["task"],ids=index,methods=METHODS,
                        keys=KEYS,values=values,parameters=params,positions=first,nominal=nominal,
                        sensor=record["sha"],panel=sha(panel),trials=total)
        temp.replace(path)
    print(meta["scene"],len(index),total,flush=True)
    return dict(file=path.name,sha=sha(path),trials=total,observations=len(index),source=sha(source),
                sensor=record["sha"],panel=sha(panel),task=meta["task"],scene=meta["scene"])


def run(runs,locked,dest,expected,part,workers):
    from critic_rollouts import output_lock,write_json
    require(0<=part<SHARDS and not os.environ.get("SLURM_JOB_GPUS")
            and 0<workers<=int(os.environ["SLURM_CPUS_PER_TASK"]),"Use the specified CPU allocation")
    cfg_path=runs/"option-b-capture-v2/settings.json"
    folder=runs/"bounded-stream-v1"
    panel=runs/"contact-fresh-a6-v1"
    require(sha(locked/"complete.json")==expected and sha(cfg_path)==ds.SETTINGS_SHA
            and sha(panel/"complete.json")==ds.PANEL,"Settings, forecast or panel changed")
    report=json.loads((locked/"complete.json").read_text())
    require(report["format"]=="bounded-predictions-v1" and sha(locked/"assigned.npz")==report["assigned"]
            and sha(folder/"complete.json")==report["stream"]
            and all(sha(HERE/k)==h for k,h in report["codes"].items()),"Changed choices or code")
    measurements=json.loads((folder/"complete.json").read_text())
    cfg=json.loads(cfg_path.read_text())["config"]
    design,entries=ds.assignments(runs)
    base=runs/ds.SOURCE
    with np.load(locked/"assigned.npz",allow_pickle=False) as f:
        p={s:f[s] for s in f.files}
    require(not p["original"].any(),"Changed original commands")
    sensor_noise=bi.query_noise()
    jobs=[]
    for (name,e,idx),record in zip(entries,measurements["rows"],strict=True):
        if name!="query":
            continue
        assigned=design["goal"][tuple(idx.T)]
        require(len(set(assigned))==1 and record["file"]==e["file"]==base.joinpath(e["file"]).name,
                "Query assignment changed")
        if assigned[0]%SHARDS!=part:
            continue
        file=e["file"]
        est=np.stack([options(m,p,*idx.T) for m in METHODS],axis=2)
        jobs.append((cfg,base/file,panel/file,folder/file,record,dest,idx,design["query"][tuple(idx.T)],
                     est,sensor_noise[tuple(idx.T)]))
    require(len(jobs)==108//SHARDS,"Wrong layout count")
    summary=dict(format="bounded-replay-v1",part=part,shards=SHARDS,methods=list(METHODS),reference=expected,
                 programs={k:sha(HERE/k) for k in VERSIONS},settings=ds.SETTINGS_SHA)
    with output_lock(dest):
        plan=dest/"plan.json"
        if plan.exists():
            require(json.loads(plan.read_text())==summary,"Archive from a different run")
        else:
            require(not any(dest.glob("*.npz")),"Found an unrelated archive")
            write_json(plan,summary)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows=list(pool.map(worker,jobs))
        require(all(sha(dest/r["file"])==r["sha"] for r in rows)
                and sum(r["observations"] for r in rows)==ds.BLOCKS*ds.Q//SHARDS,
                "Incomplete replay")
        write_json(dest/"complete.json",dict(**summary,rows=rows,job=os.environ.get("SLURM_JOB_ID")))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for key in ("runs","locked","dest"):
        p.add_argument(key,type=Path)
    p.add_argument("--expected",required=True)
    p.add_argument("--part",type=int,required=True)
    p.add_argument("--workers",type=int,required=True)
    run(**vars(p.parse_args()))
