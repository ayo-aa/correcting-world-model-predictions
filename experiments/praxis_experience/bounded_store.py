"""Write recurrent estimates into bounded slots. Serializing each bank ends the write phase."""
from __future__ import annotations
from pathlib import Path
from argparse import ArgumentParser
import json
import numpy as np
import torch
import bounded_inputs as bi
import bounded_stream as design
import joint_match as match
import joint_model as jm
import joint_scales as scales
from joint_schedule import LOCK
from joint_response import require
from collect_response import sha

HERE=Path(__file__).resolve().parent
FILES=("bounded_store.py","bounded_inputs.py","bounded_stream.py","joint_match.py","joint_model.py",
       "joint_scales.py","joint_prefix.py","joint_mixture.py","BOUNDED_RECALL.md")
MATCH="e5c45a411893e6d5f0483e5f8cd634eff6ae94411635059f3409699359834047"
MEASURED="eed932bfa20dc797d4c07d44cb84e5e820b299ba0622c507ddae13157a1a4609"
RULES=("learned","scales","fifo","reservoir","archive")


def sealed(base):
    evidence=base/"joint-locked-v1/locked.json"
    require(sha(evidence)==LOCK and sha(base/"fit-joint-cpu/complete.json")==json.loads(
        evidence.read_text())["models"] and sha(base/"fit-match-v2/complete.json")==MATCH
        and bi.source_digest(base)==MEASURED,"Changed encoder, matcher or observations")


def score(rule,nets,u,y,p,occupied=None):
    prior=None
    if occupied is not None:
        require(occupied.shape==p.shape[:2] and occupied.any(1).all(),"Empty or mismatched bank")
        prior=np.column_stack((.5*occupied/occupied.sum(1,keepdims=True),np.full(len(p),.5)))
    if rule=="learned":
        logits=match.log_ratio(nets,u,y,p)
        return scales.posterior(logits,np.zeros(len(u)),prior=prior)
    if rule=="scales":
        return scales.recall(u,y,p,nodes=321,prior=prior)["probability"]
    raise ValueError(rule)


def write(values,count,times,entry,t,prob=None):
    """Merge with one slot or overwrite the oldest among the least frequently used."""
    occupied=count>0
    require(np.array_equal(occupied,times>=0) and values.shape[:2]==count.shape==times.shape
            and entry.shape==values[:,0].shape and np.isfinite(entry).all(),"Invalid memory")
    idx=np.arange(len(values))
    # Widen the byte times before using an out-of-range sentinel.
    priority=np.where(count==count.min(1,keepdims=True),times.astype(np.int32),np.iinfo(np.int32).max)
    replace=priority.argmin(1)
    require(np.array_equal(count[idx,replace],count.min(1)),"Eviction violated the frequency rule")
    require(np.all((count!=count[idx,replace,None]) | (times>=times[idx,replace,None])),
            "Eviction violated the chronological tie break")
    merge=np.zeros(len(values),bool)
    if t:
        require(prob is not None and len(prob)==len(values) and prob.shape[1]==min(t,values.shape[1])+1
                and np.allclose(prob.sum(1),1.) and np.min(prob)>=0,"Wrong candidate probabilities")
        merge=prob[:,-1]<.5
        chosen=prob[:,:-1].argmax(1)
        require(occupied[idx[merge],chosen[merge]].all(),"Merged an empty slot")
        replace=np.where(merge,chosen,replace)
    count[idx,replace]=1+merge*count[idx,replace]
    times[idx,replace]=t
    values[idx,replace]=entry


def store(u,y,theta,rule,nets,slots=design.SLOTS):
    """One update at a time. Only estimates, counts and write times survive."""
    n,steps=theta.shape[:2]
    require(n>0 and slots>0 and slots<=steps and steps<=127 and u.shape==y.shape==(n,steps,13,7)
            and theta.shape==(n,steps,2,7) and np.isfinite(theta).all() and rule in RULES,"Wrong stream")
    if rule in ("fifo","reservoir","archive"):
        if rule=="archive":
            slots=steps
        times=np.tile(np.arange(steps-slots,steps,dtype=np.int8),(n,1))
        if rule=="reservoir":
            require(n%2==0,"Pair reservoir draws")
            g=np.random.default_rng(772818)
            times=g.random((n//2,steps)).argsort(1)[:,:slots].astype(np.int8).repeat(2,0)
        return theta[np.arange(n)[:,None],times],np.ones_like(times),times
    values=np.zeros((n,slots,2,7))
    count=np.zeros((n,slots),np.int8)
    times=np.full((n,slots),-1,np.int8)
    for t in range(steps):
        p=score(rule,nets,u[:,t],y[:,t],values[:,:min(t,slots)],count[:,:min(t,slots)]>0) if t else None
        write(values,count,times,theta[:,t],t,p)
        print(rule,t+1,flush=True)
    expected=theta[np.arange(n)[:,None],times]
    expected[count==0]=0.
    np.testing.assert_array_equal(values,expected)
    return values,count,times


def run(base,out,rules):
    torch.set_num_threads(1)
    sealed(base)
    rules=tuple(rules)
    require(len(set(rules))==len(rules) and set(rules)<=set(RULES),"Invalid write policies")
    u,y,_=bi.load(base,"write")
    u,y=(x.reshape(-1,design.WRITES,13,7) for x in (u,y))
    observer=jm.load(base/"fit-joint-cpu","gru")
    nets=match.load(base,base/"fit-match-v2")
    encoded=jm.infer(observer,u,y).astype(float)
    out.mkdir(exist_ok=False)
    report=dict(format="bounded-store-v1",models=LOCK,matcher=MATCH,stream=MEASURED,
                versions={k:sha(HERE/k) for k in FILES},stores={})
    for rule in rules:
        values,count,times=store(u,y,encoded,rule,nets)
        file=out/(rule+".npz")
        np.savez_compressed(file,values=values,count=count,times=times)
        report["stores"][rule]=dict(file=file.name,sha=sha(file),slots=values.shape[1],
            bytes_per_bank=sum(x.nbytes//len(x) for x in (values,count,times)))
    (out/"complete.json").write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n")


def reload(folder,rule):
    report=json.loads((folder/"complete.json").read_text())
    require(report["format"]=="bounded-store-v1" and report["models"]==LOCK and report["matcher"]==MATCH
            and report["stream"]==MEASURED and report["versions"]=={k:sha(HERE/k) for k in FILES},
            "Saved memory provenance mismatch")
    slot=report["stores"][rule]
    file=folder/(rule+".npz")
    require(file.name==slot["file"] and sha(file)==slot["sha"],"Changed bank")
    with np.load(file,allow_pickle=False) as f:
        values,count,times=f["values"],f["count"],f["times"]
    w=design.WRITES if rule=="archive" else design.SLOTS
    require(values.shape==(design.BLOCKS*2,w,2,7) and count.shape==times.shape==values.shape[:2]
            and (count>=0).all() and (count.sum(1)>0).all() and np.array_equal(count==0,times==-1)
            and (times>=-1).all() and (times<design.WRITES).all() and (values[count==0]==0).all()
            and np.isfinite(values).all() and all(len(np.unique(r[r>=0]))==sum(r>=0) for r in times),
            "Invalid memory values, counts or times")
    return values,count,times


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--rules",nargs="+",choices=RULES,required=True)
    run(**vars(p.parse_args()))
