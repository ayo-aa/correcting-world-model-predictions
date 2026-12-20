"""Value of information when only the simulated mechanism is uncertain.

Give a planner every outcome in every possible world at the present state.
Before revealing the world, choose one move per goal maximizing average
utility over the four equally likely possibilities. Next reveal the delay,
the pad friction, or both. Compare these privileged planners to a lookup
based on which delay the observed arm motion fits best. All planners have
access to the test outcome table, so they bound the value of information
about hidden settings and cannot serve as practical controllers.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from arm_data import prepare,lag_error
from arm_branches import WORLDS,PROBES,HORIZONS
from arm_protocol import TEST
from arm_score import choose
from native_readout import uncertainty
from surface_analysis import sha


def conditional(d,labels):
    """Average alternative outcomes over compatible hidden states."""
    labels=np.broadcast_to(labels,d.shape[:2])
    match=labels[:,:,None]==labels[:,None,:]
    w=match/match.sum(-1,keepdims=True)
    return np.einsum("nuv,nva->nua",w,d)


def eval_choices(d,labels):
    score=conditional(d,labels)
    loss,move,keep,_=choose(score,d)
    return np.stack([loss,move,keep],-1)


def arm_class(t,ix,probe,allowed):
    r=np.repeat(ix,len(TEST))
    w=np.tile(TEST,len(ix))
    error=lag_error(t,r,w,probe)[:,:,allowed]
    fit=np.linalg.norm(error,axis=-1).mean(1)
    return allowed[fit.argmin(-1)].reshape(len(ix),len(TEST))


def group_summary(p,ix,data):
    result={}
    group=p.group[ix]
    for label in ("all",*np.unique(p.task)):
        g=np.unique(group if label=="all" else group[p.task[ix]==label])
        scenes=np.array([p.meta[i]["scene"] for i in g])
        s={}
        for key,values in data.items():
            avg=np.stack([values[group==i].mean((0,1)) for i in g])
            s[key]={k:uncertainty(scenes,v) for k,v in zip(("avg","move","keep"),avg.T,strict=True)}
        result[label]=s
    return result


def run(root,out,h):
    t=prepare(root,h)
    ix=np.flatnonzero(t.p.split=="eval")
    worlds=np.asarray(WORLDS)[list(TEST)]
    friction,delay=worlds.T
    delay=delay.astype(int)
    allowed=np.unique(delay)
    d=np.linalg.norm(t.y[ix][:,TEST],axis=-1).max(-1)
    costs={key:eval_choices(d,lab) for key,lab in (
        ("unknown",np.zeros_like(delay)),("friction",friction),("delay",delay),("both",np.arange(len(delay))))}
    for k in ("delay","friction"):
        assert (costs[k].mean(1)<=costs["unknown"].mean(1)+1.e-6).all()
    assert np.max(costs["both"])<1.e-6
    rates={}
    for a,name in enumerate(PROBES):
        estimate=arm_class(t.trial,ix,a,allowed)
        rates[name]=float((estimate==delay).mean())
        # Use estimated labels to pick a row of the true delay-specific mean utility.
        pred=np.where((estimate==allowed[0])[:,:,None],
               d[:,delay==allowed[0]].mean(1,keepdims=True),d[:,delay==allowed[1]].mean(1,keepdims=True))
        costs["estimate_"+name]=np.stack(choose(pred,d)[:3],-1)
    unknown=costs["unknown"]
    costs["delay_contribution"]=.5*(unknown-costs["delay"]+costs["friction"]-costs["both"])
    costs["friction_contribution"]=.5*(unknown-costs["friction"]+costs["delay"]-costs["both"])
    # The two order-averaged contributions partition the gain from perfect information.
    np.testing.assert_allclose(costs["delay_contribution"]+costs["friction_contribution"],
                               unknown-costs["both"],atol=1.e-7)
    results=group_summary(t.p,ix,costs)
    means=unknown.mean(1)
    results.update(h=h,code=sha(Path(__file__)),classification_rates=rates,decisions=len(ix),
        nonzero=(means>1.e-6).sum(0).tolist(),over_mm=(means>=1.).sum(0).tolist())
    out.mkdir(exist_ok=True)
    (out/f"h{h}.json").write_text(json.dumps(results,allow_nan=False,indent=2)+"\n")
    np.savez_compressed(out/f"h{h}.npz",ix=ix,worlds=worlds,**costs)
    print(h,{k:round(v["avg"][0],4) for k,v in results["all"].items()},rates,flush=True)


if __name__=="__main__":
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("root",type=Path)
    q.add_argument("out",type=Path)
    q.add_argument("--h",type=int,nargs="+",default=[12,3,6,18],choices=HORIZONS)
    args=q.parse_args()
    for h in args.h:
        run(args.root,args.out,h)
