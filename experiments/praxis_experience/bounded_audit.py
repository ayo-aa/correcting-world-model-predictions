"""Verify all assigned histories, delayed estimates, applied feedback and recorded outcomes."""
from __future__ import annotations

from pathlib import Path
import json
import numpy as np

from collect_response import sha
import bounded_inputs as bi
import bounded_replay as replay
import bounded_stream as stream
import bounded_forecasts as prior
import joint_update as update
from joint_response import require
from bounded_replay import KEYS,METHODS,DYNAMIC,SHARDS

B,Q=stream.BLOCKS,stream.Q
M,K=len(METHODS),len(KEYS)
HERE=Path(__file__).resolve().parent


def schedule(base):
    """Reconstruct the entire schedule and require four independent manifests before scoring."""
    runs=base/"runs"
    roots=[runs/f"bounded-roll-{p}-v2" for p in range(SHARDS)]
    require(all((directory/"complete.json").is_file() for directory in roots),"Incomplete replay shards")
    require(sha(runs/"contact-fresh-a6-v1/complete.json")==stream.PANEL,"Changed original panel")
    reports=[]
    expected={}
    for part,folder in enumerate(roots):
        info=json.loads((folder/"complete.json").read_text())
        plan=json.loads((folder/"plan.json").read_text())
        wanted=dict(format="bounded-replay-v1",part=part,shards=SHARDS,methods=list(METHODS),
                    reference=prior.REFERENCE,programs={k:sha(HERE/k) for k in replay.VERSIONS},
                    settings=stream.SETTINGS_SHA)
        require(plan==wanted and {k:v for k,v in info.items() if k not in ("rows","job")}==wanted
                and len(info["rows"])==108//SHARDS,"Altered protocol or part")
        for record in info["rows"]:
            f=record["file"]
            require(f==Path(f).name and f not in expected and sha(folder/f)==record["sha"]
                    and sha(runs/stream.SOURCE/f)==record["source"]
                    and sha(runs/"bounded-stream-v1"/f)==record["sensor"]
                    and sha(runs/"contact-fresh-a6-v1"/f)==record["panel"],"Changed scene record")
            expected[f]=(part,folder/f,record)
        reports.append(dict(part=part,job=info["job"],sha=sha(folder/"complete.json")))
    require(len(expected)==108,"Incomplete target panel")
    return expected,reports


def actions(commands,early):
    """Vectorize the declared inverse including the two unedited observations."""
    delta=np.diff(commands,axis=-2)[:,None,:,:]
    b=early[:,:,0,None,:]
    g=early[:,:,1,None,:]
    applied=np.clip(-b+1.5*g*delta,-.12,.12)
    applied[:,:,:2,:]=0.
    return applied


def validate_sensor(u,z,noise,theta,positions,actual,methods=METHODS):
    n=len(u)
    require(positions.shape==(n,2,len(methods),12,7) and actual.shape==(n,2,len(methods),2,2,7),
            "Unexpected early sensor or parameter arrays")
    check=np.broadcast_to(z[:,None,None,1:3],positions[:,:,:,:2].shape)
    np.testing.assert_array_equal(check,positions[:,:,:,:2])
    np.testing.assert_array_equal(theta,actual[:,:,:,0])
    for name in methods:
        j=methods.index(name)
        if name in replay.WAIT:
            np.testing.assert_array_equal(positions[:,:,j],np.broadcast_to(z[:,None,1:],(n,2,12,7)))
        if name not in DYNAMIC:
            np.testing.assert_array_equal(actual[:,:,j,0],actual[:,:,j,1])
            continue
        fixed=methods.index(name+"_fixed")
        np.testing.assert_array_equal(positions[:,:,j],positions[:,:,fixed])
        applied=actions(u,theta[:,:,j])
        raw=np.broadcast_to(z[:,None,:1],(n,2,1,7))
        measured=np.concatenate((raw,positions[:,:,j]),axis=2)+noise[:,None]
        predicted=update.infer(u.repeat(2,0),measured.reshape(-1,13,7),applied.reshape(-1,12,7),
                               noise=.002,nodes=321)
        np.testing.assert_allclose(predicted,actual[:,:,j,1].reshape(-1,2,7),rtol=0,atol=1.e-9)
    return True


def validate_outcomes(values,nominal,params):
    require(values.ndim==4 and values.shape[1:]==(2,M,K) and np.isfinite(values).all() and
            np.isfinite(nominal).all() and nominal.shape==(K,) and nominal[5]==nominal[6]==0.,
            "Missing trial outcomes or failed nominal replication")
    require(np.isin(values[...,[0,1,2,3,11]],(0.,1.)).all() and
            (values[...,2]<=values[...,1]).all() and (values[...,1]<=values[...,0]).all() and
            ((values[...,4]>=0)==(values[...,0]==1)).all() and (values[...,0]*values[...,3]==0).all()
            and (values[...,5:]>=0.).all() and np.max(values[...,8])<=1. and np.max(values[...,9])<=120.+1.e-9,"Invalid events or motor edit")
    for name in ("original","wait","wait001","local","local_fixed"):
        k=METHODS.index(name)
        np.testing.assert_array_equal(values[:,0,k],values[:,1,k])
        np.testing.assert_array_equal(params[:,0,k],params[:,1,k])
    require(not values[:,:,METHODS.index("original"),9].any(),"Modified control plans")
    total=0
    for i in range(len(values)):
        cache={}
        for h in range(2):
            for j,key in enumerate(METHODS):
                identity=(key in replay.WAIT,key in DYNAMIC,tuple(params[i,h,j,0].ravel()))
                if identity in cache:
                    a,b=cache[identity]
                    np.testing.assert_array_equal(values[i,h,j],values[i,a,b])
                    np.testing.assert_array_equal(params[i,h,j],params[i,a,b])
                cache[identity]=h,j
        total+=len(cache)
    return total


def verify(base):
    expected,sources=schedule(base)
    estimates,_,_=prior.read(base)
    design,rows=stream.assignments(base/"runs")
    u,_,z=bi.load(base,"query")
    noise=bi.query_noise()
    values=np.full((B,Q,2,M,K),np.nan)
    seen=np.zeros((B,Q),int)
    executions=0
    for name,entry,idx in rows:
        if name!="query":
            continue
        part,path,record=expected.pop(entry["file"])
        i=tuple(idx.T)
        require((design["goal"][i]%SHARDS==part).all() and len(idx)==record["observations"]==66
                and entry["task"]==record["task"] and entry["scene"]==record["scene"],"Changed assignment")
        with np.load(path,allow_pickle=False) as f:
            require(record["task"]==str(f["task"]) and record["scene"]==int(f["scene"])
                    and tuple(f["methods"])==METHODS and tuple(f["keys"])==KEYS
                    and record["sensor"]==str(f["sensor"]) and record["panel"]==str(f["panel"]),
                    "Invalid scene or source identity")
            np.testing.assert_array_equal(f["ids"],idx)
            params=f["parameters"]
            first=f["positions"]
            theta=np.stack([estimates[method.removesuffix("_fixed")][i] for method in METHODS],axis=2)
            validate_sensor(u[i],z[i],noise[i],theta,first,params)
            obs=f["values"]
            nominal=f["nominal"]
            count=validate_outcomes(obs,nominal,params)
            require(count==int(f["trials"])==record["trials"],"Unexpected simulation count")
            ordinary=idx[:,1]==10
            np.testing.assert_array_equal(obs[ordinary,0,METHODS.index("original")],
                                          np.broadcast_to(nominal,(ordinary.sum(),K)))
            values[i]=obs
            seen[i]+=1
            executions+=count
    require(not expected and (seen==1).all() and np.isfinite(values).all(),"Overlaps or gaps in paired cells")
    return values,dict(sources=sources,executions=executions,assigned=B*Q*2*M,
                       reference=prior.REFERENCE,program=sha(Path(__file__)))
