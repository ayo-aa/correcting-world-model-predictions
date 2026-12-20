"""Replay sealed cross-task corrections and verify the causal current-task control."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np

from drive_followup import _base
from drive_trials import SWITCH,HERE,sha,replay
from joint_gate import KEYS,branch
from joint_probes import machines
from joint_response import inverse,require

FORMAT="joint-transfer-v1"
NAMES=("joint_rollout.py","joint_gate.py","joint_response.py","joint_probes.py",
       "drive_followup.py","drive_trials.py","timing_replay.py","collect_response.py")


def local(theta,commands,observed):
    """Require thirteen consecutive sensor states before exposing the estimate."""
    count=0
    def act(a,b,measurement,ratio):
        nonlocal count
        t=count
        count+=1
        if t<=12:
            np.testing.assert_array_equal(measurement,observed[t])
            np.testing.assert_array_equal(a,commands[t])
            if t<12:
                np.testing.assert_array_equal(b,commands[t+1])
                return np.zeros_like(a)
        return inverse(theta,b-a,ratio)
    return act


def worker(args):
    from praxis_sim.config import SimConfig,from_dict
    from praxis_sim.env import SimEnv
    cfg,runs,pair,folder,conditions,methods,estimates,target=args
    source,panel=pair
    meta,u,q,v,z=replay._inputs(source,panel)
    require(meta["role"]=="test" and meta["scene"]==target["scene"] and target["source"]==sha(source),
            "Target identity or starting prefix changed")
    path=runs/"joint-probe-test-v1"/target["file"]
    require(sha(path)==target["sha"],"Local calibration branch changed")
    with np.load(path,allow_pickle=False) as f:
        requests=f["joint"][0]
        observed=f["observed"][:,0]
    c=from_dict(SimConfig,cfg)
    c.task.name=meta["task"]
    c.scene.assets_dir=os.environ["PRAXIS_SIM_CACHE"]
    opts=c.env_config()
    opts.render=False
    values=[]
    trials=0
    true=machines("test")
    with SimEnv(opts) as env:
        base=_base(env,meta,u,q,v,z,None)
        # Every shard verifies the unaltered episode before attempting any edit.
        nominal=branch(env,base,true[0],exact=True)[0]
        for slot,k in enumerate(conditions):
            batch=[]
            cache={}
            for method,theta in zip(methods,estimates[slot],strict=True):
                fresh=method in ("local_gru","local_physical")
                key=(fresh,tuple(theta.ravel()))
                if key not in cache:
                    policy=local(theta,requests,observed[k]) if fresh else None
                    outcome,trace=branch(env,base,true[k],theta,policy=policy)
                    np.testing.assert_array_equal(trace[:12,1],requests[1:])
                    if fresh or method=="original":
                        np.testing.assert_array_equal(trace[:12,4],observed[k,1:])
                        np.testing.assert_array_equal(trace[:12,2],np.zeros((12,7)))
                    if method=="original" and k==0:
                        np.testing.assert_array_equal(nominal,outcome)
                    cache[key]=outcome
                    trials+=1
                batch.append(cache[key])
            values.append(np.stack(batch))
    row=dict(scene=meta["scene"],task=meta["task"],source=sha(source),panel=sha(panel),
             probe=target["sha"],trials=trials)
    file=folder/source.name
    with file.open("xb") as f:
        np.savez_compressed(f,**row,methods=methods,conditions=conditions,keys=KEYS,
                            values=np.stack(values),nominal=nominal)
    row["file"]=file.name
    row["sha"]=sha(file)
    print(meta["scene"],trials,flush=True)
    return row


def run(runs,reference,out,expected,part,total,workers):
    require(not os.environ.get("SLURM_JOB_GPUS") and 0<workers<=int(os.environ["SLURM_CPUS_PER_TASK"]),
            "Use a compatible CPU allocation")
    require(0<=part<total<=25,"Unexpected shard number")
    require(sha(reference/"complete.json")==expected,"Estimates manifest changed")
    info=json.loads((reference/"complete.json").read_text())
    require(info["estimates"]==sha(reference/"estimates.npz") and
            all(sha(HERE/k)==h for k,h in info["programs"].items()),"The sealed predictor or its code changed")
    target=runs/"joint-probe-test-v1/complete.json"
    require(sha(target)==info["source"],"Local measurements changed")
    samples=sorted(json.loads(target.read_text())["rows"],key=lambda r:r["scene"])
    settings=runs/"option-b-capture-v2/settings.json"
    require(sha(settings)==replay.SETTINGS_SHA,"Unexpected simulator configuration")
    cfg=json.loads(settings.read_text())["config"]
    jobs=replay._jobs(runs,runs/"contact-test-v1")
    require(len(jobs)==len(samples)==54 and [r["scene"] for r in samples]==info["targets"],
            "Unexpected scene assignment")
    methods=info["methods"]
    conditions=np.arange(25)[part::total].tolist()
    with np.load(reference/"estimates.npz",allow_pickle=False) as z:
        require(set(z.files)==set(methods) and not z["original"].any(),"Invalid comparison group")
        # Require the Linux simulator to reproduce the original Linux draws exactly.
        # The locked Mac diagnostic rounds a multiply/add differently at ~1.74e-18.
        # Execute the sealed numbers as stored, with no recomputation of any estimate.
        recorded=np.array(json.loads(target.read_text())["machines"])
        np.testing.assert_array_equal(machines("test"),recorded)
        np.testing.assert_allclose(z["informed"],np.broadcast_to(recorded,(54,25,2,7)),rtol=0.,atol=2.e-18)
        values=np.stack([z[k][:,conditions] for k in methods],axis=2)
    out.mkdir(parents=True,exist_ok=False)
    batch=[(cfg,runs,pair,out,conditions,methods,est,t) for pair,est,t in zip(jobs,values,samples,strict=True)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=list(pool.map(worker,batch))
    require(all(sha(out/r["file"])==r["sha"] for r in rows),"Incomplete output")
    report=dict(format=FORMAT,reference=expected,settings=sha(settings),programs={k:sha(HERE/k) for k in NAMES},
                rows=rows,job=os.environ.get("SLURM_JOB_ID"),conditions=conditions,methods=methods,fields=KEYS,
                part=part,total=total,nominal=len(rows),branches=sum(r["trials"] for r in rows),
                cells=len(rows)*len(conditions)*len(methods))
    (out/"complete.json").write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("runs","reference","out"):
        p.add_argument(k,type=Path)
    p.add_argument("--expected",required=True)
    for k in ("part","total","workers"):
        p.add_argument("--"+k,type=int,required=True)
    run(**vars(p.parse_args()))
