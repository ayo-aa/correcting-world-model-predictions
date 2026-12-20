"""Commit cross-task correction estimates using only fitting, selection and earlier practice."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import torch
import joint_model as jm
import joint_identify as ji
from joint_choose import choose
from joint_model import sha, check
from joint_probes import machines
from drive_unseen import jobs

HERE=Path(__file__).resolve().parent
FILES=("JOINT_TRANSFER.md","joint_response.py","joint_gate.py","joint_probes.py","joint_model.py",
       "joint_identify.py","joint_choose.py","lock_joint.py")
SEED=718533


def assignments(n=54):
    """Source schedule chosen independently of states, responses, estimates and outcomes."""
    check(n%6==0,"Require six layouts per target task")
    rng=np.random.default_rng(SEED)
    index=np.empty((n,25),dtype=int)
    for i in range(0,n,6):
        src=rng.permutation(12)
        order=rng.permutation(6)
        for c in range(25):
            source_task=(order+c)%2
            layout=src[(order//2+c//2+int(i//6))%12]
            index[i:i+6,c]=source_task*12+layout
    return index


def select_probe(x,y,nets):
    u,z,future,target=jm.validation_pairs(x,y)
    choices={}
    stats={}
    for kind,estimate in (("gru",jm.infer(nets["gru"],u,z)),
                          ("mlp",jm.infer(nets["mlp"],u,z)),("physical",ji.infer(u,z))):
        err=ji.predict(future,target[:,0],estimate)-target[:,1:]
        mae=(np.abs(err)*1000.).mean((1,2)).reshape(-1,6).mean(0)
        choices[kind]=int(mae.argmin())
        stats[kind]=mae.tolist()
    return choices,stats


def measure(x,y):
    rng=np.random.default_rng(SEED+1)
    motion=np.broadcast_to(x[:,None,:,:,:],y.shape)
    z=y.copy()
    z[:,:,:,1:]+=rng.normal(size=(*z.shape[:2],1,12,7))*jm.NOISE
    return motion,z


def source_estimates(x,y,nets,choice,ref):
    index=choose(x,y[:,0,0,0],ref)
    u,z=measure(x,y)
    z0=z[:,:,0]
    u0=u[:,:,0]
    theta=jm.infer(nets["gru"],u0,z0)
    physical=ji.infer(u0,z0)
    rng=np.random.default_rng(SEED+2)
    shift=np.r_[1,1+rng.permutation(24)]
    while np.any(shift[1:]==np.arange(1,25)):
        shift[1:]=1+rng.permutation(24)
    controls=dict(original=np.zeros_like(theta),gru=theta,mlp=jm.infer(nets["mlp"],u0,z0),
                  physical=physical,offset=ji.infer_offset(u0,z0),wrong=theta[:,shift])
    prior=np.zeros_like(theta)
    prior[:,:,1,:]=.075
    controls["population"]=prior
    for kind,probe in choice.items():
        a,b=u[:,:,probe],z[:,:,probe]
        controls["best_"+kind]=ji.infer(a,b) if kind=="physical" else jm.infer(nets[kind],a,b)
    a=np.arange(len(index))
    controls["active_gru"]=jm.infer(nets["gru"],u[a,:,index],z[a,:,index])
    controls["active_physical"]=ji.infer(u[a,:,index],z[a,:,index])
    for k,v in controls.items():
        check(v.shape==(24,25,2,7) and np.isfinite(v).all(), "Unexpected estimate shape")
    return controls,index.tolist(),shift.tolist()


def lock(runs,trained,dest):
    torch.set_num_threads(1)
    fit,sel,pr=[runs/f"joint-probe-{k}-v1" for k in ("fit","select","practice")]
    info=json.loads((trained/"complete.json").read_text())
    check(info["train"]==sha(fit/"complete.json") and info["validation"]==sha(sel/"complete.json"),
          "The training or selection panel changed")
    ref=jm.read(fit,"fit")[0][:,0]
    vx,vy,_=jm.read(sel,"select")
    nets={k:jm.load(trained,k) for k in jm.METHODS}
    choice,val=select_probe(vx,vy,nets)
    x,y,source=jm.read(pr,"practice")
    check([r["task"] for r in source]==["lift_cube"]*12+["cube_in_tray"]*12,"Unexpected practice order")
    estimates,selection,shuffle=source_estimates(x,y,nets,choice,ref)
    targets,_=jobs(runs)
    targets=sorted(targets,key=lambda r:r["scene"])
    check(len(targets)==54 and all(len({r["task"] for r in targets[i:i+6]})==1 for i in range(0,54,6)),
          "Expected nine groups of six assigned target layouts")
    schedule=assignments()
    check(np.all(np.sum(schedule>=12,axis=0)==27),"Practice task imbalance")
    dest.mkdir(parents=True,exist_ok=False)
    path=dest/"estimates.npz"
    with path.open("xb") as f:
        np.savez_compressed(f,**estimates,assignments=schedule)
    record=dict(sha=sha(path),models=sha(trained/"complete.json"),
        training=info["train"],selection=info["validation"],practice=sha(pr/"complete.json"),
        code={k:sha(HERE/k) for k in FILES},seed=SEED,sources=[r["scene"] for r in source],
        targets=[r["scene"] for r in targets],methods=list(estimates),active=selection,mismatch=shuffle,
        local_noise_seed=SEED+3,fixed=choice,validation_mrad=val)
    (dest/"locked.json").write_text(json.dumps(record,indent=2,sort_keys=True)+"\n")
    print(sha(dest/"locked.json"),choice,selection)
    return record


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("runs","trained","dest"):
        p.add_argument(k,type=Path)
    lock(**vars(p.parse_args()))
