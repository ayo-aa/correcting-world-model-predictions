"""Replay each assigned motor, delaying the edit until observed prefix checks pass."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import numpy as np
from joint_response import inverse,require,ZERO
from joint_gate import branch,KEYS
from drive_followup import _base
from drive_trials import replay,sha,HERE
from joint_stream import plan,REPS,SETTINGS_SHA

METHODS=("original","local","recall","last1","shuffled","known","local12","mix12")
CODES=("recall_rollout.py","joint_response.py","joint_gate.py","joint_stream.py","drive_followup.py",
       "drive_trials.py","timing_replay.py","collect_response.py")


def after(k,theta):
    count=0
    def act(a,b,observed,ratio):
        nonlocal count
        count+=1
        if count<=k:
            return np.zeros_like(a)
        return inverse(theta,b-a,ratio)
    return act


def worker(job):
    from praxis_sim.config import SimConfig,from_dict
    from praxis_sim.env import SimEnv
    cfg,pair,record,path,dest,truth,estimates,indices=job
    source,panel=pair
    meta,u,q,v,z=replay._inputs(source,panel)
    require(sha(path)==record["sha"] and sha(source)==record["source"] and record["bank"]=="query"
            and record["scene"]==meta["scene"] and meta["role"]=="test","Query identity changed")
    with np.load(path) as f:
        ids=f["ids"]
        np.testing.assert_array_equal(indices,ids[:,0]*REPS+ids[:,1])
        commanded=f["command"]
        observed=f["observed"]
    local=from_dict(SimConfig,cfg)
    local.task.name=meta["task"]
    local.scene.assets_dir=os.environ["PRAXIS_SIM_CACHE"]
    opts=local.env_config()
    opts.render=False
    cache_count=0
    values=np.empty((len(ids),2,len(METHODS),len(KEYS)))
    with SimEnv(opts) as env:
        base=_base(env,meta,u,q,v,z,None)
        nominal=branch(env,base,ZERO,exact=True)[0]
        for i,(motor,arrays) in enumerate(zip(truth,estimates,strict=True)):
            cache={}
            for b in range(2):
                for a,method in enumerate(METHODS):
                    k=12 if method in ("original","local12","mix12") else 2
                    est=arrays[b,a]
                    key=(k,tuple(est.ravel()))
                    if key not in cache:
                        outcome,trace=branch(env,base,motor,policy=after(k,est))
                        np.testing.assert_array_equal(commanded[1:k+1],trace[:k,1])
                        np.testing.assert_array_equal(observed[i,:k],trace[:k,3])
                        np.testing.assert_array_equal(observed[i,1:k+1],trace[:k,4])
                        np.testing.assert_array_equal(trace[:k,2],np.zeros((k,7)))
                        if method=="original":
                            np.testing.assert_array_equal(trace[:,2],np.zeros_like(trace[:,2]))
                        cache[key]=outcome
                    values[i,b,a]=cache[key]
            cache_count+=len(cache)
    for k in ("local","original","local12","mix12"):
        j=METHODS.index(k)
        np.testing.assert_array_equal(values[:,0,j],values[:,1,j])
    file=dest/path.name
    with file.open("xb") as f:
        np.savez_compressed(f,indices=indices,methods=METHODS,fields=KEYS,values=values,
                            nominal=nominal,scene=meta["scene"],task=meta["task"],trials=cache_count)
    print(meta["scene"],cache_count,flush=True)
    return dict(file=file.name,sha=sha(file),source=sha(path),scene=meta["scene"],n=len(ids),trials=cache_count)


def run(runs,locked,out,expected,workers):
    require(not os.environ.get("SLURM_JOB_GPUS") and 0<workers<=int(os.environ["SLURM_CPUS_PER_TASK"]),
            "Use a CPU allocation")
    settings=runs/"option-b-capture-v2/settings.json"
    require(sha(settings)==SETTINGS_SHA and sha(locked/"complete.json")==expected,"Wrong locked run")
    cfg=json.loads(settings.read_text())["config"]
    earlier=json.loads((locked/"complete.json").read_text())
    sensor=runs/"joint-stream-test-v1"
    require(sha(sensor/"complete.json")==earlier["measurements"] and
            sha(locked/"predictions.npz")==earlier["predictions"] and earlier["primary"]==2 and
            all(sha(HERE/f)==h for f,h in earlier["programs"].items()),"Wrong estimator, sensors or estimates")
    probe=json.loads((sensor/"complete.json").read_text())
    machines=plan("test")[0]
    np.testing.assert_array_equal(machines,probe["draws"])
    n=len(machines)*REPS
    with np.load(locked/"predictions.npz") as z:
        all_est=np.stack([z[k] for k in METHODS],1).reshape(n,2,len(METHODS),2,7)
        targets=z["targets"].reshape(-1)
    require(not all_est[:,:,0].any() and np.isfinite(all_est).all(),"Invalid correction")
    mapping={r["file"]:r for r in probe["rows"] if r["bank"]=="query"}
    jobs=[]
    for src,panel in replay._jobs(runs,runs/"contact-test-v1"):
        item=mapping[src.name]
        path=sensor/src.name
        with np.load(path) as f:
            ids=f["ids"]
        index=ids[:,0]*REPS+ids[:,1]
        require((targets[index]==item["scene"]).all(),"Wrong target assignment")
        jobs.append((cfg,(src,panel),item,path,out,machines[ids[:,0]],all_est[index],index))
    np.testing.assert_array_equal(np.sort(np.concatenate([j[-1] for j in jobs])),np.arange(n))
    out.mkdir(exist_ok=False)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=list(pool.map(worker,jobs))
    require(len(rows)==54 and sum(r["n"] for r in rows)==n and all(
        sha(out/r["file"])==r["sha"] for r in rows),"Incomplete output")
    report=dict(format="recall-rollout-v1",reference=expected,rows=rows,branches=sum(r["trials"] for r in rows),
                cells=n*2*len(METHODS),job=os.environ["SLURM_JOB_ID"],programs={f:sha(HERE/f) for f in CODES})
    (out/"complete.json").write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("runs","locked","out"):
        parser.add_argument(k,type=Path)
    parser.add_argument("--expected",required=True)
    parser.add_argument("--workers",type=int,required=True)
    run(**vars(parser.parse_args()))
