"""Write past motor estimates and test their relevance using a noisy arm prefix."""
from __future__ import annotations
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
import torch

import joint_model as jm
import joint_prefix as prefix
import joint_stream as stream
import joint_identify as physics
from joint_schedule import LOCK
from joint_model import check,sha

SEED=935530
PRIMARY=2
HERE=Path(__file__).resolve().parent
SCALES=(1.,1.25,1.5,2.,2.5,3.)
VERSIONS=("joint_recall.py","joint_prefix.py","joint_mixture.py","joint_model.py","joint_identify.py",
          "joint_stream.py","joint_response.py","JOINT_RECALL.md")


def load(runs,role):
    """Keep observed streams separate from the assigned arm identities used by the scorer."""
    path=runs/f"joint-stream-{role}-v1"
    report=json.loads((path/"complete.json").read_text())
    check(report["format"]=="joint-stream-v1" and report["role"]==role and
          all(sha(HERE/k)==h for k,h in report["programs"].items()),"Collection changed")
    motor,entries=stream.allocate(runs,role)
    np.testing.assert_allclose(motor,report["draws"],atol=2.e-18,rtol=0.)
    n=len(motor)
    source=np.full((n,2,13,7),np.nan)
    queries=np.full((n,stream.REPS,2,13,7),np.nan)
    scenes=np.zeros((n,stream.REPS),int)
    source_scene=np.zeros(n,int)
    for (name,raw,ids),row in zip(entries,report["rows"],strict=True):
        file=path/row["file"]
        check(name==row["bank"] and raw["file"]==file.name and row["source"]==raw["sha"] and
              row["scene"]==raw["scene"] and row["task"]==raw["task"] and sha(file)==row["sha"],
              "Unexpected scene, role or file")
        with np.load(file,allow_pickle=False) as z:
            np.testing.assert_array_equal(ids,z["ids"])
            labels=ids[:,0],ids[:,1]
            values=np.stack((np.broadcast_to(z["command"],z["observed"].shape),z["observed"]),axis=1)
            if name=="write":
                source[ids[:,0]]=values
                source_scene[ids[:,0]]=raw["scene"]
            else:
                queries[labels]=values
                scenes[labels]=raw["scene"]
    check(np.isfinite(source).all() and np.isfinite(queries).all() and
          not set(source_scene).intersection(scenes.ravel()),"Missing measurements or overlapping scenes")
    rng=np.random.default_rng(SEED+(role=="test"))
    def sensors(a):
        cmd,raw=np.moveaxis(a,-3,0)
        y=raw.copy()
        y[...,1:,:]+=rng.normal(0.,jm.NOISE,size=y[...,1:,:].shape)
        return cmd,y,raw
    return sensors(source),sensors(queries.reshape(-1,2,13,7)),source_scene,scenes


def banks(theta):
    """Write each interaction once. Present both contextual histories to each query."""
    n=len(theta)
    check(theta.shape==(n,2,7) and n%16==0,"Expected independent pairs of eight memories")
    record=np.empty((n//16,2,8,2,7),dtype=float)
    for i,item in enumerate(theta):
        record[i//16,(i//8)%2,i%8]=item
    idx=np.arange(n).repeat(stream.REPS)
    return record[idx//16].reshape(-1,8,2,7)


def labels(n):
    """Used only for selection scores, diagnostics and the known-match comparator."""
    i=np.arange(n)//(2*stream.REPS)
    returning=(i//8)%2==np.arange(n)%2
    return returning,i%8


def posterior(log_old,log_new):
    """Prior odds of returning versus unfamiliar are one to one."""
    a=np.column_stack((log_old-np.log(log_old.shape[1]),log_new))
    return a-logsumexp(a,axis=1,keepdims=True)


def select(command,observed,memories):
    """Choose predictive noise on independent tray measurements by nine-class log loss."""
    returning,correct=labels(len(command))
    truth=np.where(returning,correct,8)
    w=np.arange(len(command))
    grid=[]
    old={a:prefix.candidate_log_likelihood(command,observed,memories,noise=.001*a) for a in SCALES}
    for b in SCALES:
        _,log_new=prefix.infer(command,observed,noise=.001*b,return_log=True)
        for a,log_old in old.items():
            score=posterior(log_old,log_new)
            grid.append((float(-score[w,truth].mean()),a,b))
    loss,a,b=min(grid)
    return dict(memory=.001*a,novel=.001*b,loss=loss,grid=grid)


def recall(command,observed,memories,config):
    """Apply a posterior-weighted update, using no labels or future measurements."""
    local=prefix.infer(command,observed)
    _,log_new=prefix.infer(command,observed,noise=config["novel"],return_log=True)
    log_old=prefix.candidate_log_likelihood(command,observed,memories,noise=config["memory"])
    probability=np.exp(posterior(log_old,log_new))
    def combine(candidates):
        return (probability[:,-1,None,None]*local+
                np.einsum("bi,bijk->bjk",probability[:,:-1],candidates))
    return combine(memories),local,combine(np.roll(memories,1,axis=1)),probability


def inputs(base,role):
    model=base/"fit-joint-cpu"
    record=base/"joint-locked-v1/locked.json"
    check(sha(record)==LOCK and sha(model/"complete.json")==json.loads(record.read_text())["models"],
          "Wrong practice encoder")
    data,queries,earlier,targets=load(base/"runs",role)
    model_set=jm.load(model,"gru")
    memory=banks(jm.infer(model_set,*data[:2]))
    return model_set,memory,queries,earlier,targets


def prefix_pair(queries,k):
    return tuple(v[:,:k+1].repeat(2,axis=0) for v in queries[:2])


def calibrate(base,output):
    torch.set_num_threads(1)
    _,mem,queries,_,_=inputs(base,"select")
    config={str(k):select(*prefix_pair(queries,k),mem) for k in (1,PRIMARY,4)}
    info=dict(config=config,files={f:sha(HERE/f) for f in VERSIONS},source=LOCK,
              validation=sha(base/"runs/joint-stream-select-v1/complete.json"))
    with output.open("x") as f:
        json.dump(info,f,indent=2,allow_nan=False)
    print(sha(output),[{k:v for k,v in c.items() if k!="grid"} for c in config.values()])


def metrics(mean,trial,replicates=20000):
    count=len(trial)
    blocks=trial.reshape(count//(16*stream.REPS),-1).mean(1)
    idx=np.random.default_rng(SEED+91).integers(0,len(blocks),size=(replicates,len(blocks)))
    return dict(value=float(mean),interval=np.percentile(blocks[idx].mean(1),[2.5,97.5]).tolist())


def diagnose(y,commands,estimates,k,probs,mem):
    """Score only unobserved future angles. Simulate the entire path from the common start."""
    flag,slot=labels(len(probs))
    z=y.repeat(2,axis=0)
    q=commands.repeat(2,axis=0)
    losses={name:1000*np.abs(physics.predict(q,z[:,0],v)[:,k:]-z[:,k+1:]).mean((-1,-2))
            for name,v in estimates.items()}
    accept=probs[:,-1]<.5
    best=probs[:,:8].argmax(1)
    hit=(accept & (best==slot))
    full={}
    for label,mask in (("return",flag),("novel",~flag)):
        summary={}
        summary["n"]=int(mask.sum())
        summary["means"]={name:float(v[mask].mean()) for name,v in losses.items()}
        summary["comparisons"]={}
        for name,v in losses.items():
            for anchor in ("recall","local"):
                if name==anchor:
                    continue
                delta=v[mask]-losses[anchor][mask]
                summary["comparisons"][name+"_minus_"+anchor]=metrics(delta.mean(),delta)
        for key,x in (("acceptance",accept),("memory_mass",1-probs[:,-1])):
            summary[key]=metrics(x[mask].mean(),x[mask])
        if label=="return":
            summary["correct"]=metrics(hit[mask].mean(),hit[mask])
            summary["wrong"]=float((accept & (best!=slot))[mask].mean())
            summary["intervening"]={}
            for lag in range(8):
                keep=mask & (7-slot==lag)
                summary["intervening"][str(lag)]=dict(n=int(keep.sum()),accepted_correct=float(hit[keep].mean()),
                    error_mrad=float(losses["recall"][keep].mean()),local_mrad=float(losses["local"][keep].mean()))
        full[label]=summary
    pair=losses["recall"][~flag]-losses["recall"][flag]
    full["novel_minus_return"]=metrics(pair.mean(),pair)
    # Shared current measurements must yield identical output in the no-memory control.
    np.testing.assert_array_equal(losses["local"][flag],losses["local"][~flag])
    return full


def evaluate(base,config_path,dest,expected):
    torch.set_num_threads(1)
    check(sha(config_path)==expected,"Calibration manifest changed")
    cfg=json.loads(config_path.read_text())
    check(cfg["validation"]==sha(base/"runs/joint-stream-select-v1/complete.json")
          and cfg["files"]=={f:sha(HERE/f) for f in VERSIONS},"Calibration inputs or code changed")
    networks,mem,queries,source_scene,targets=inputs(base,"test")
    commands,measured,truth=queries
    mask,slot=labels(len(mem))
    stats={}
    save={}
    for k in (1,PRIMARY,4):
        config=cfg["config"][str(k)]
        pair=prefix_pair(queries,k)
        theta,local,shuffled,p=recall(*pair,mem,config)
        known=np.where(mask[:,None,None],mem[np.arange(len(mem)),slot],local)
        estimates=dict(recall=theta,local=local,shuffled=shuffled,known=known,original=np.zeros_like(theta))
        for width in (1,2,4):
            estimates[f"last{width}"]=recall(*pair,mem[:,-width:],config)[0]
        stats[str(k)]=diagnose(truth,commands,estimates,k,p,mem)
        if k==PRIMARY:
            for name,value in estimates.items():
                save[name]=value
            save["local12"]=jm.infer(networks,commands,measured).repeat(2,axis=0)
            save["mix12"]=prefix.infer(commands,measured).repeat(2,axis=0)
            save["probability"]=p
    dest.mkdir(exist_ok=False)
    np.savez_compressed(dest/"predictions.npz",**save,targets=targets,sources=source_scene)
    report=dict(format="joint-recall-v1",calibration=expected,programs=cfg["files"],primary=PRIMARY,
                measurements=sha(base/"runs/joint-stream-test-v1/complete.json"),models=cfg["source"],
                results=stats,predictions=sha(dest/"predictions.npz"))
    (dest/"complete.json").write_text(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+"\n")
    print(sha(dest/"complete.json"))
    for k,group in stats.items():
        for label in ("return","novel"):
            v=group[label]
            print(k,label,v["means"],v["acceptance"],v.get("correct"),v["comparisons"]["local_minus_recall"])


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("config",type=Path)
    p.add_argument("--dest",type=Path)
    p.add_argument("--expected")
    args=p.parse_args()
    if args.dest:
        evaluate(args.base,args.config,args.dest,args.expected)
    else:
        calibrate(args.base,args.config)
