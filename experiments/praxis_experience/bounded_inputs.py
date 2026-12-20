"""Verify arm measurements and add matched encoder noise to paired histories."""
from __future__ import annotations
import json
import numpy as np
import bounded_stream as study
from joint_response import require
from collect_response import sha

NOISE_SEED=19707423
NOISE=.001


def sensor_noise(shape,seed):
    rng=np.random.default_rng(seed)
    noise=rng.normal(0.,NOISE,size=shape)
    noise[...,0,:]=0.
    return noise


def query_noise():
    return sensor_noise((study.BLOCKS,study.Q,13,7),NOISE_SEED+1)


def source_digest(base):
    return sha(base/"runs/bounded-stream-v1/complete.json")


def load(base,kind):
    require(kind in ("write","query"),"Use a write or query window")
    runs=base/"runs"
    folder=runs/"bounded-stream-v1"
    info=json.loads((folder/"complete.json").read_text())
    require(info["format"]=="bounded-stream-v1" and info["source"]==study.SRC and info["seed"]==study.SEED
            and info["settings"]==study.SETTINGS_SHA and
            info["versions"]=={k:sha(study.HERE/k) for k in study.FILES},"Sensor protocol changed")
    d,entries=study.assignments(runs)
    n=study.WRITES+2 if kind=="write" else study.Q
    x=np.full((study.BLOCKS,n,13,7),np.nan)
    z=np.full_like(x,np.nan)
    filled=np.zeros((study.BLOCKS,n),int)
    for (bank,row,idx),record in zip(entries,info["rows"],strict=True):
        require(bank==record["bank"] and row["file"]==record["file"] and record["scene"]==row["scene"]
                and record["task"]==row["task"] and len(idx)==record["count"]
                and record["source"]==row["sha"],"Trajectory source changed")
        if kind!=bank:
            continue
        path=folder/row["file"]
        require(path.parent==folder and sha(path)==record["sha"],"Movement archive changed")
        with np.load(path,allow_pickle=False) as f:
            np.testing.assert_array_equal(f["ids"],idx)
            x[tuple(idx.T)]=f["command"]
            z[tuple(idx.T)]=f["observed"]
            filled[tuple(idx.T)]+=1
    require((filled==1).all() and np.isfinite(x).all() and np.isfinite(z).all(),"Incomplete sensor traces")
    if kind=="query":
        return x,z+query_noise(),z
    t=study.WRITES
    blocks=np.arange(study.BLOCKS)[:,None]
    src=np.broadcast_to(np.arange(t),(study.BLOCKS,2,t)).copy()
    src[blocks,1,d["pos"]]=np.arange(t,t+2)
    x0=x[np.arange(study.BLOCKS)[:,None,None],src]
    z0=z[np.arange(study.BLOCKS)[:,None,None],src]
    np.testing.assert_array_equal(x0[:,0],x0[:,1])
    noise=sensor_noise((study.BLOCKS,t,13,7),NOISE_SEED)
    y=z0+noise[:,None]
    return x0,y,z0
