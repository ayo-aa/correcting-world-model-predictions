"""Score goal-conditioned generation without choosing commands after replay."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from image_tracks import project
from loop_plan import sha
from reliability_contrast import bodies
from reliability_ranking import group_matrix
import retarget_trial as study
import retarget as model
import retarget_sim as simulator

TOL=.25
SOURCES=("action","video")


def length(x):
    return np.linalg.norm(x,axis=-1)


def evaluate(src,request,data):
    """Score all colors named in the goal and average within one call."""
    a=study.SOURCE
    b=study.TARGET
    ids=bodies(src["objects"])
    ok=ids>=0
    index=ids[ok]
    np.testing.assert_array_equal(request["included"],np.broadcast_to(ok,(len(a),3)))
    start=np.take(src["positions"][a,model.H],index,axis=1)
    target=np.take(src["positions"][b,model.H],index,axis=1)
    achieved=np.take(data["positions"][:,:,-1],index,axis=2)
    np.testing.assert_array_equal(achieved[:,0],start)
    np.testing.assert_array_equal(request["paths"][:,0],src["commands"][a,:model.H])
    for i,c in enumerate(a):
        for k in simulator.READ:
            np.testing.assert_array_equal(data[k][i,0],src[k][c,1:1+model.H])
    planned=model.commands(src["commands"][a,:model.H],request["params"])
    np.testing.assert_array_equal(planned,request["paths"])
    desired=project(target)-project(start)
    np.testing.assert_allclose(request["goal"][:,ok],desired,rtol=0.,atol=1.e-10)
    screen=project(achieved)
    movement=screen-project(start)[:,None]
    error=length(screen-project(target)[:,None])
    mm=length(achieved-target[:,None])*1000.
    prediction=np.take(request["prediction"],np.flatnonzero(ok),axis=2)
    initial=error[:,0:1]
    closer=initial-error
    originally=mm[:,0:1]
    active=initial>TOL
    # Requested movement estimates use the same goal for the final comparison.
    changed=(planned!=planned[:,:1]).any((2,3))
    same_teacher=(planned==src["commands"][b,None,:model.H]).all((2,3))
    z=request["params"]
    record=dict(pixel=error.mean(2),physical=mm.mean(2),gain=closer.mean(2),
        improved=(closer>TOL).mean(2),worse=(closer< -TOL).mean(2),
        matched=(error<=TOL).mean(2),active=np.broadcast_to(active,error.shape).mean(2),
        active_match=(active&(error<=TOL)).mean(2),quiet_loss=(~active&(error>TOL)).mean(2),
        active_error=(error*active).mean(2),quiet_error=(error*~active).mean(2),
        maximum=np.broadcast_to(initial,error.shape).mean(2),
        physical_gain=(originally-mm).mean(2),movement=length(movement).mean(2),
        changed=changed.astype(float),teacher=same_teacher.astype(float),
        prediction_error=length(prediction-movement).mean(2),
        predicted_distance=length(prediction-desired[:,None]).mean(2),
        mm_command=1000.*model.SCALE*length(z[...,:3]),closure=model.GRIP*np.abs(z[...,3]),
        ik=(data["ik"][:,:,-1]>data["initial_flags"][0]).astype(float),
        invalid=(data["bad_row"][:,:,-1]>data["initial_flags"][1]).astype(float),
        hit=data["success"].any(2).astype(float),failed=data["failed"].any(2).astype(float))
    if not all(np.isfinite(v).all() and v.shape==changed.shape for v in record.values()):
        raise ValueError("Invalid goal scores")
    return record


def summarize(values,tasks,scenes,complete):
    labels,w=group_matrix(tasks,scenes,tasks)
    if complete and len(labels)!=16:
        raise ValueError("Incomplete transfer tasks")
    methods=model.METHODS
    names=list(values)
    stack=np.stack([values[k] for k in names],axis=-1)
    if stack.shape!=(len(tasks),4,len(methods),len(names)):
        raise ValueError("Misaligned commands")
    n=len(labels)
    rng=np.random.default_rng(412842)
    samples=rng.multinomial(n,np.ones(n)/n,size=study.DRAWS)/n if complete else None
    summary={}
    for i,key in enumerate(SOURCES):
        rows=stack[:,2*i:2*i+2].mean(1)
        units=np.einsum("ta,akm->ktm",w,rows)
        block={m:x for m,x in zip(methods,units,strict=True)}
        for a,b in study.PAIRED_TESTS:
            block[a+"__minus__"+b]=block[a]-block[b]
        outcomes={}
        for label,y in block.items():
            avg=y.mean(0)
            if complete:
                trial=np.einsum("st,tm->sm",samples,y)
                bands=np.percentile(trial,[2.5,97.5],axis=0).T.tolist()
            else:
                bands=[None]*len(names)
            outcomes[label]={k:dict(mean=float(v),interval=band,units=u.tolist())
                for k,v,band,u in zip(names,avg,bands,y.T,strict=True)}
        summary[key]=outcomes
    return summary,labels


def run(root,phase):
    spec,_,_=study.plan(root)
    requests=root/"retarget"/phase
    outcomes=root/("generated-"+phase)
    names=sorted(requests.glob("*.npz"))
    if (not names or {p.name for p in names}!={p.name for p in outcomes.glob("*.npz")} or
            (phase=="held" and len(names)!=96)):
        raise ValueError("Missing or unpaired simulator executions")
    parts=[]
    index=[]
    for f in names:
        src=root/"cross"/f.name
        path=outcomes/f.name
        with np.load(f,allow_pickle=False) as a,np.load(path,allow_pickle=False) as v,np.load(
                src,allow_pickle=False) as r:
            if (str(a["spec"])!=spec or str(a["source"])!=sha(src) or str(v["requested"])!=sha(f)
                    or str(v["spec"])!=spec or str(v["source"])!=sha(src) or not bool(v["verified"])
                    or str(v["script"])!=sha(Path(simulator.__file__))):
                raise ValueError("Unverified exposure")
            meta=json.loads(str(r["metadata"]))
            for k in ("task","scene","call"):
                assert v[k].item()==meta[k]
            for data in (a,v):
                np.testing.assert_array_equal(data["pair"],study.PAIRED)
                np.testing.assert_array_equal(data["methods"],model.METHODS)
            srcdata={k:r[k] for k in ("commands","objects",*simulator.READ)}
            parts.append(evaluate(srcdata,dict(a),dict(v)))
            index.append((meta["task"],meta["scene"],meta["call"],str(v["job"])))
    t,s,c,j=[np.array(a) for a in zip(*index,strict=True)]
    if phase=="held":
        expected={(task,scene,call) for task in study.NEW_TASKS for scene in simulator.native.SEEDS
                  for call in simulator.native.CALLS}
        if set(zip(t,s,c,strict=True))!=expected:
            raise ValueError("Mismatched evaluation grid")
    elif not set(t)<=set(study.ORIGINS):
        raise ValueError("Use source tasks in development")
    values={k:np.stack([p[k] for p in parts]) for k in parts[0]}
    stats,keys=summarize(values,t,s,phase=="held")
    out=root/"retarget"/(phase+"-"+str(len(names)))
    report=dict(protocol=spec,units=keys.tolist(),count=len(parts),jobs=np.unique(j).tolist(),stats=stats)
    out.with_suffix(".json").write_text(json.dumps(report,indent=1,allow_nan=False)+"\n")
    np.savez_compressed(out.with_suffix(".npz"),spec=spec,task=t,scene=s,call=c,methods=model.METHODS,**values)
    print("Verified",phase,len(names),len(keys),spec)
    for label in SOURCES:
        print(label,{k:round(stats[label][k]["pixel"]["mean"],5) for k in model.METHODS})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("phase",choices=("source","held"))
    args=p.parse_args()
    run(args.root,args.phase)
