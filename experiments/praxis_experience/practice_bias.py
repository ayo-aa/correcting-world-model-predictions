"""Diagnose mean and conditional prediction error after chosen practice.

The optimal constant shift and linear mapping both use evaluation outcomes.
They quantify how much error changing levels could explain. No fitted term
from this audit is available to a predictor or an acquisition policy.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import choose_instrument as prior
from response_score import stable_mix
from partial_execution import sha

MODES=prior.MODES
SEEDS=prior.experiment.SEEDS
DRAWS=prior.base.f.audit.DRAWS
METRICS=("brier","bias","level","centered","linear","cov","spread","event","quiet")
PAIRS=tuple((k,"random") for k in MODES if k!="random")


def grouped(q,p,y):
    """Average the sufficient moments before applying nonlinear functions."""
    if p.ndim!=3 or y.shape!=p.shape[1:] or y.dtype!=bool or not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError("Expected finite probabilities and binary labels")
    z=y.astype(float)
    values=np.stack([p,p*p,p*z,p*0+z,(p-z)**2,(p-z)**2*z,(p-z)**2*(1-z)],axis=-1).mean(2)
    samples=[]
    keys=None
    w=stable_mix(q["task"],q["scene"],len(z))
    for a in values:
        ids,x=prior.base.f.audit.grouped(q,a)
        if keys is None:
            keys=ids
        np.testing.assert_array_equal(ids,keys)
        np.testing.assert_allclose(w@a,x.mean(0),atol=1.e-11)
        samples.append(x)
    return np.stack(samples),keys


def components(moments):
    """Return error contributions in the same units as squared probability."""
    mu,p2,pz,base,brier,event,quiet=np.moveaxis(moments,-1,0)
    bias=mu-base
    spread=np.maximum(p2-mu*mu,0.)
    cov=pz-base*mu
    level=bias*bias
    centered=base*(1-base)+spread-2*cov
    linear=base*(1-base)-np.maximum(cov,0.)**2/np.where(spread>1.e-14,spread,np.inf)
    np.testing.assert_allclose(centered+level,brier,atol=1.e-11)
    np.testing.assert_allclose(event+quiet,brier,atol=1.e-11)
    if np.any(linear>centered+1.e-11) or np.any(linear< -1.e-11):
        raise ValueError("Invalid moment audit")
    return np.stack([brier,bias,level,centered,linear,cov,spread,event,quiet],axis=-1)


def resample(rows,pairs=PAIRS,draws=DRAWS):
    """Recalculate the squared bias independently by order in each draw."""
    rng=np.random.default_rng(2743)
    n,g,_=next(iter(rows.values())).shape
    a=rng.multinomial(n,np.ones(n)/n,size=draws)/n
    b=rng.multinomial(g,np.ones(g)/g,size=draws)/g
    vals={}
    for k,v in rows.items():
        point=components(v.mean(1)).mean(0)
        samples=np.einsum("si,ijk->sjk",b,v.transpose(1,0,2),optimize=True)
        sample=np.einsum("si,sij->sj",a,components(samples))
        vals[k]=np.vstack((point,sample))
    for u,v in pairs:
        vals[u+"__minus__"+v]=vals[u]-vals[v]
    return {k:{m:dict(mean=float(t),interval=band.tolist())
                 for m,t,band in zip(METRICS,v[0],np.percentile(v[1:],[2.5,97.5],axis=0).T,strict=True)}
            for k,v in vals.items()}


def run(root,phase):
    parent=prior.plan(root)
    folder=root/"feedback/choose"
    record=dict(parent=parent,code=sha(__file__),draws=DRAWS,pairs=PAIRS,
        design="Decompose squared probability error per fit. Estimate the squared error of the "
               "mean forecast and the remaining centered error. Separate quiet and active examples. "
               "Measure the residual after unconstrained intercept and nonnegative slope adjustment. "
               "These explanatory fits use the evaluation labels and may go outside the unit interval.")
    path=folder/"bias.json"
    text=json.dumps(record,sort_keys=True,indent=2)+"\n"
    if not path.exists():
        path.write_text(text)
    if path.read_text()!=text:
        raise ValueError("Changed diagnostic design")
    if phase=="plan":
        return
    _,_,large=prior.base.f.data(root,phase)
    if phase=="held" and (len(large["scene"])!=384 or len(set(large["task"]))!=16):
        raise ValueError("Incomplete transfer data")
    for level in ("low","full"):
        p=folder/level
        q=prior.base.f.gentle_data.dataset(root,phase,large) if level=="low" else large
        event=prior.base.mm(prior.base.vector(q["displacement"]))>prior.g.LIMIT
        original=json.loads((p/(phase+"-control.json")).read_text())
        if original["spec"]!=parent:
            raise ValueError("Changed parent")
        out={}
        for suffix,mode in (("","camera"),("-control","exact")):
            with np.load(p/(phase+suffix+".npz"),allow_pickle=False) as a:
                if str(a["exposure"])!=original["exposure"]:
                    raise ValueError("Mismatched acquisitions")
                rows={}
                for label in MODES:
                    rows[label],ids=grouped(q,a[label],event)
                    np.testing.assert_array_equal(ids,original["groups"])
                out[mode]=resample(rows)
                for label in MODES:
                    np.testing.assert_allclose(out[mode][label]["brier"]["mean"],
                        original["scores"][label+"-"+mode]["brier"]["mean"],atol=1.e-11)
                target=("fixed" if level=="low" else "likely")+"__minus__random"
                print(phase,level,mode,np.round([out[mode][target][k]["mean"] for k in METRICS],5),flush=True)
        (p/(phase+"-bias.json")).write_text(json.dumps(dict(results=out,plan=sha(path),
            source=sha(p/(phase+"-control.json"))),indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("phase",choices=("plan","pilot","source","held"))
    args=ap.parse_args()
    run(args.root,args.phase)
