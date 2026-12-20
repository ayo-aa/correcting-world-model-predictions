"""Cross frozen memory writers with readers. Every branch refits on the actual edited trajectory."""
from __future__ import annotations
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import os
import numpy as np

import bounded_stream as ds
import bounded_inputs as inputs
from bounded_replay import Edit, branch, KEYS, VERSIONS, ZERO, _base, replay
from collect_response import sha
from joint_response import require

HERE=Path(__file__).resolve().parent
SPLITS=2
MAIN="8bfa2a6c3d6b42c0887dadfc60fef55ffa8dd84b0a2731f4e3f6a0c5ca558cab"
DISTANCE="ef9b9a8c3e9d8cee9d9497f6df949d012eb9733f9cbfcc907bc8d6af3194cf13"
POLICIES=("physical_read","learned_read","diagonal","diagonal_physical")
SOURCES=(*VERSIONS,"bounded_supplement.py","BOUNDED_SUPPLEMENT.md")


def estimates(folder):
    arrays=[]
    for directory,receipt,labels in (("bounded-assigned-v2",MAIN,POLICIES[:2]),
                                     ("bounded-distance-v1",DISTANCE,POLICIES[2:])):
        root=folder/directory
        check=json.loads((root/"complete.json").read_text())
        require(sha(root/"complete.json")==receipt and sha(root/"assigned.npz")==check["assigned"],
                "Changed estimate or serial order")
        with np.load(root/"assigned.npz",allow_pickle=False) as z:
            arrays.extend(z[m] for m in labels)
    x=np.stack(arrays,3)
    require(x.shape==(ds.BLOCKS,ds.Q,2,len(POLICIES),2,7) and np.isfinite(x).all(),"Invalid initial estimates")
    return x


def protocol(part):
    return dict(format="bounded-supplement-v1",part=part,shards=SPLITS,main=MAIN,distance=DISTANCE,
                methods=list(POLICIES),keys=list(KEYS),hashes={n:sha(HERE/n) for n in SOURCES},
                settings=ds.SETTINGS_SHA,panel=ds.PANEL)


def worker(job):
    from praxis_sim.config import SimConfig,from_dict
    from praxis_sim.env import SimEnv
    cfg,runs,folder,entry,sensing,idx,arms,initial,noise=job
    path=folder/entry["file"]
    source=runs/ds.SOURCE/path.name
    panel=runs/"contact-fresh-a6-v1"/path.name
    sensor=runs/"bounded-stream-v1"/path.name
    require(sha(source)==sensing["source"] and sha(sensor)==sensing["sha"]
            and sensing["file"]==path.name,"Changed recordings or estimation features")
    if path.exists():
        with np.load(path,allow_pickle=False) as f:
            np.testing.assert_array_equal(f["ids"],idx)
            np.testing.assert_array_equal(f["initial"],initial)
            count=int(f["count"])
    else:
        meta,u,q,v,z=replay._inputs(source,panel)
        require(meta["scene"]==entry["scene"] and meta["task"]==entry["task"]
                and meta["role"]=="fresh","Unexpected evaluation scene")
        with np.load(sensor,allow_pickle=False) as f:
            np.testing.assert_array_equal(f["ids"],idx)
            commands,previous=f["command"],f["observed"]
        config=from_dict(SimConfig,cfg)
        config.task.name=entry["task"]
        config.scene.assets_dir=os.environ["PRAXIS_SIM_CACHE"]
        spec=config.env_config()
        spec.render=False
        shape=initial.shape[:3]
        values=np.full((*shape,len(KEYS)),np.nan)
        fitted=np.full_like(initial,np.nan)
        first=np.full((*shape,12,7),np.nan)
        count=0
        with SimEnv(spec) as env:
            base=_base(env,meta,u,q,v,z,None)
            nominal=branch(env,base,ZERO,exact=True)[0]
            for i,truth in enumerate(arms):
                memo={}
                for h,j in np.ndindex(shape[1:]):
                    theta=initial[i,h,j]
                    key=tuple(theta.ravel())
                    if key not in memo:
                        # All methods differ only in the estimate supplied at decision 3.
                        policy=Edit("learned",theta,noise[i])
                        result,trace=branch(env,base,truth,policy=policy)
                        updated=policy.validate(trace,commands,previous[i])
                        np.testing.assert_array_equal(updated[0],theta)
                        memo[key]=result,updated[1],trace[:12,4].copy()
                    values[i,h,j],fitted[i,h,j],first[i,h,j]=memo[key]
                count+=len(memo)
        require(all(np.isfinite(x).all() for x in (values,fitted,first)),"Unauditable outcome")
        temp=path.with_suffix(".partial")
        with temp.open("wb") as f:
            np.savez_compressed(f,ids=idx,initial=initial,final=fitted,positions=first,values=values,
                                nominal=nominal,count=count,scene=entry["scene"],task=entry["task"])
        temp.replace(path)
    print(entry["scene"],len(idx),count,flush=True)
    return dict(file=path.name,scene=entry["scene"],task=entry["task"],sha=sha(path),sensor=sha(sensor),
                panel=sha(panel),source=sha(source),count=count)


def run(runs,out,part,workers):
    from critic_rollouts import output_lock,write_json
    require(0<=part<SPLITS and not os.environ.get("SLURM_JOB_GPUS")
            and 0<workers<=int(os.environ["SLURM_CPUS_PER_TASK"]),"Unexpected CPU assignment")
    cfg_path=runs/"option-b-capture-v2/settings.json"
    records=runs/"bounded-stream-v1/complete.json"
    require(sha(cfg_path)==ds.SETTINGS_SHA and sha(runs/"contact-fresh-a6-v1/complete.json")==ds.PANEL and
            sha(records)=="eed932bfa20dc797d4c07d44cb84e5e820b299ba0622c507ddae13157a1a4609",
            "Changed input recordings")
    cfg=json.loads(cfg_path.read_text())["config"]
    study,entries=ds.assignments(runs)
    initial=estimates(runs)
    noise=inputs.query_noise()
    jobs=[]
    for (name,entry,ids),sensor in zip(entries,json.loads(records.read_text())["rows"],strict=True):
        if name!="query":
            continue
        k=tuple(ids.T)
        goals=study["goal"][k]
        require(len(ids)==66 and np.all(goals==goals[0]),"Assignment mismatch")
        if goals[0]%SPLITS==part:
            jobs.append((cfg,runs,out,entry,sensor,ids,study["query"][k],initial[k],noise[k]))
    require(len(jobs)==108//SPLITS,"Missing scenes")
    with output_lock(out):
        plan=out/"plan.json"
        signature=protocol(part)
        if plan.exists():
            require(json.loads(plan.read_text())==signature and not (out/"complete.json").exists(),
                    "Incompatible or completed replay")
        else:
            require(not any(out.glob("*.npz")),"Resume requires a plan")
            write_json(plan,signature)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows=list(pool.map(worker,jobs))
        require(all(sha(out/r["file"])==r["sha"] for r in rows),"Changing replay files")
        write_json(out/"complete.json",dict(**signature,rows=rows,job=os.environ.get("SLURM_JOB_ID")))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("runs","out"):
        p.add_argument(k,type=Path)
    p.add_argument("--part",required=True,type=int)
    p.add_argument("--workers",required=True,type=int)
    run(**vars(p.parse_args()))
