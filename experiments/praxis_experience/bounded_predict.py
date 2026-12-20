"""Lock recalled corrections and delayed local comparators before simulating actions."""
from __future__ import annotations
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np
import torch
from collect_response import sha
import bounded_store as store
import bounded_inputs as bi
import bounded_stream as protocol
import joint_match as match
import joint_scales as scales
import joint_prefix as physics
from joint_response import require

HERE=Path(__file__).resolve().parent
CODES=(*store.FILES,"bounded_predict.py","joint_update.py")
READERS=(*store.RULES,"learned_read","physical_read")


def both(a):
    """All comparisons within a query use identical observations for the two histories."""
    return np.repeat(a[:,:,None],2,axis=2)


def lookup(nets,cmd,y,local,bank,rule):
    """The sensor prefix stops after exactly two completed, unedited commands."""
    values,count,_=bank
    require(cmd.shape==y.shape==(protocol.BLOCKS,protocol.Q,3,7),"Supply two measurements")
    i=np.arange(len(values)).reshape(-1,1,2)
    index=np.broadcast_to(i,(len(cmd),cmd.shape[1],2)).ravel()
    x=both(cmd).reshape(-1,3,7)
    z=both(y).reshape(-1,3,7)
    recalled=values[index]
    p=store.score(rule,nets,x,z,recalled,count[index]>0)
    require(np.isfinite(p).all() and np.allclose(p.sum(1),1.) and (p[:,:-1][count[index]==0]==0.).all(),
            "A slot is invalid or receives unnormalized probability")
    estimate=scales.combine(p,recalled,both(local).reshape(-1,2,7))
    return estimate.reshape(len(cmd),cmd.shape[1],2,2,7),p.reshape(len(cmd),cmd.shape[1],2,-1)


def run(base,out):
    torch.set_num_threads(1)
    store.sealed(base)
    out.mkdir(exist_ok=False)
    u,y,_=bi.load(base,"query")
    n,h=u.shape[:2]
    x,z=u[:,:,:3].copy(),y[:,:,:3].copy()
    local=physics.infer(x.reshape(-1,3,7),z.reshape(-1,3,7),noise=.002,nodes=321).reshape(n,h,2,7)
    banks={}
    homes={"scales":base/"bounded-scales-v2","learned":base/"bounded-keys-v2"}
    for key in store.RULES:
        banks[key]=store.reload(homes["scales" if key=="scales" else "learned"],key)
    nets=match.load(base,base/"fit-match-v2")
    predictions={"local":both(local),"original":both(np.zeros_like(local))}
    details={}
    for name in READERS:
        source={"learned_read":"scales","physical_read":"learned"}.get(name,name)
        rule="scales" if name in ("scales","physical_read") else "learned"
        values,p=lookup(nets,x,z,local,banks[source],rule)
        predictions[name]=values
        details["p_"+name]=p
        details["t_"+name]=banks[source][2]
        details["count_"+name]=banks[source][1]
        print("Stored early choices",name,flush=True)
    # All early methods have returned before reading any later observations for waiting methods.
    for name,sigma in (("wait",.002),("wait001",.001)):
        theta=physics.infer(u.reshape(-1,13,7),y.reshape(-1,13,7),noise=sigma,nodes=321)
        predictions[name]=both(theta.reshape(n,h,2,7))
    for k,p in predictions.items():
        require(p.shape==(n,h,2,2,7) and np.isfinite(p).all() and (np.abs(p[...,0,:])<=.04).all()
                and (p[...,1,:]>=-.75).all() and (p[...,1,:]<=1.).all(),"Invalid arm estimates for "+k)
    for name in ("local","original","wait","wait001","fifo"):
        np.testing.assert_array_equal(predictions[name][:,:,0],predictions[name][:,:,1])
    # Perfect memory identity is used only in the separate forecast scorer.
    np.savez_compressed(out/"assigned.npz",**predictions)
    np.savez_compressed(out/"records.npz",**details)
    report=dict(format="bounded-predictions-v1",models=store.LOCK,matcher=store.MATCH,stream=store.MEASURED,
                codes={k:sha(HERE/k) for k in CODES},n=n*protocol.Q,methods=list(predictions),
                stores={k:sha(v/"complete.json") for k,v in homes.items()},
                assigned=sha(out/"assigned.npz"),records=sha(out/"records.npz"))
    (out/"complete.json").write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(sha(out/"complete.json"))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("out",type=Path)
    run(**vars(p.parse_args()))
