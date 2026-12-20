"""Separate the decision to probe, the optional readout and future task evaluation."""
from __future__ import annotations
from pathlib import Path
import json
from argparse import ArgumentParser
import numpy as np

import practice_gate as gate
from joint_response import require
from collect_response import sha

HERE=Path(__file__).resolve().parent
MODEL="8ea817aa674641ab07b60794ace1b0b119303d9501f5f9931de33ba544d8ea7e"
POLICY="2ef9bfbd1484e1d39a06c9869a6fcd939bed05d2aeb5724e24a12c52e86ac4ee"
CODES=(*gate.CODES,"practice_lock.py")
MOTORS=("original","first","routine","deliberate")


def load(root):
    p=root/"fit-practice-v2"
    meta=json.loads((p/"complete.json").read_text())
    require(sha(p/"complete.json")==MODEL and meta["policy"]==sha(p/"policy.json")==POLICY
            and meta["programs"]=={k:sha(HERE/k) for k in gate.CODES}
            and meta["observer"]==gate.MODELS,"Unrecognized observer or selector")
    return json.loads((p/"policy.json").read_text())


def identify(root):
    src=root/"runs/selective-evaluation-v1/complete.json"
    return dict(fit=MODEL,policy=POLICY,observer=gate.MODELS,measurements=sha(src),
                programs={k:sha(HERE/k) for k in CODES},decisions=list(gate.DECISIONS))


def decide(root,folder):
    """Request the first movement only. Persist every decision before asking for another observation."""
    policy=load(root)
    nets=gate.load_observer(root)
    u,z,flags=gate.read(root,"evaluation",[0])
    y=gate.measured(z,"evaluation",(0,))
    first,features,baseline=gate.observation(nets,u[:,0],y[:,0])
    score,c=gate.predict_choice(policy,features,baseline)
    require(c.shape==(2160,len(gate.DECISIONS)),"All arms must receive a decision")
    folder.mkdir(exist_ok=False)
    path=folder/"decisions.npz"
    np.savez_compressed(path,first=first,score=score,ask=c,flags=flags[:,0])
    meta=dict(**identify(root),assignments=sha(path),format="practice-decisions-v1",count=c.sum(0).tolist())
    f=folder/"complete.json"
    f.write_text(json.dumps(meta,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(sha(f),meta["count"])


def decisions(root,p,receipt):
    info=json.loads((p/"complete.json").read_text())
    require(sha(p/"complete.json")==receipt and info["format"]=="practice-decisions-v1"
            and all(info[k]==v for k,v in identify(root).items())
            and sha(p/"decisions.npz")==info["assignments"],"Changed early decisions")
    with np.load(p/"decisions.npz",allow_pickle=False) as f:
        x={k:f[k] for k in f.files}
    require(x["ask"].sum(0).tolist()==info["count"] and x["ask"].dtype==bool,"Changed trigger count")
    return x


def optional(root,previous,receipt,folder):
    """Freeze all three potential outputs for paired testing. Realized controllers use one only."""
    policy=load(root)
    x=decisions(root,previous,receipt)
    enc=gate.load_observer(root)
    u,z,flags=gate.read(root,"evaluation",[1,2])
    np.testing.assert_array_equal(z[:,0,0],z[:,1,0])
    np.testing.assert_array_equal(u[:,0,0],u[:,1,0])
    y=gate.measured(z,"evaluation",(1,2))
    extra=gate.observer.infer(enc,u,y).astype(float)
    first=x["first"]
    pooled=[gate.combine(first,extra[:,k],policy["pool"][k]["weights"]) for k in (0,1)]
    potential=np.stack([np.zeros_like(first),first,*pooled],1)
    chosen=np.where(x["ask"][:,:,None,None],potential[:,3:4],potential[:,1:2])
    idx=np.where(x["ask"][:,0])[0]
    # Compare the observed selector against an implementation that queries only requested rows.
    specific=gate.observer.infer(enc,u[idx,1],y[idx,1]).astype(float)
    got=gate.combine(first[idx],specific,policy["pool"][1]["weights"])
    np.testing.assert_allclose(chosen[idx,0],got,rtol=0,atol=2.e-7)
    np.testing.assert_array_equal(chosen[~x["ask"][:,0],0],first[~x["ask"][:,0]])
    require(potential.shape==(2160,4,2,7) and np.isfinite(potential).all(),"Invalid readout")
    folder.mkdir(exist_ok=False)
    path=folder/"estimates.npz"
    np.savez_compressed(path,potential=potential,ask=x["ask"],scores=x["score"],chosen=chosen,
                        flags=np.concatenate((x["flags"][:,None],flags),axis=1))
    report=dict(**identify(root),early=receipt,reference=sha(path),format="practice-estimates-v1",
                methods=list(MOTORS),optional_visits=len(idx),max_recompute_difference=float(np.abs(chosen[idx,0]-got).max()))
    f=folder/"complete.json"
    f.write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(sha(f),report["max_recompute_difference"])


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("folder",type=Path)
    p.add_argument("--previous",type=Path)
    p.add_argument("--receipt")
    a=p.parse_args()
    if a.previous is None and a.receipt is None:
        decide(a.root,a.folder)
    elif a.previous is not None and a.receipt:
        optional(**vars(a))
    else:
        p.error("Supply an assignment folder and its digest together.")
