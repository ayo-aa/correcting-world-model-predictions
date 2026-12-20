"""Score the forecast and the action separately under the same camera feedback."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from loop_plan import sha
from reliability_ranking import group_matrix
from reliability_contrast import endpoints
import retarget_score as previous
import retarget_sim as simulator
import reuse_trial as study


def prediction(src,a):
    truth,_,included=endpoints(src["positions"],src["objects"])
    target=truth[study.old.TARGET,-1]
    mask=a["included"]
    np.testing.assert_array_equal(mask,np.broadcast_to(included,mask.shape))
    np.testing.assert_array_equal(target*mask[...,None],a["destination"])
    y=a["estimated"]
    x=a["baseline"]
    anchor=truth[study.old.SOURCE,-1]
    np.testing.assert_array_equal(x[:,study.METHODS.index("exact")],anchor)
    np.testing.assert_array_equal(a["goal"],(target-anchor)*mask[...,None])
    norm=previous.length
    def avg(q):
        return q[:,:,included].mean(2)
    error=norm(y-target[:,None])
    prior=norm(x-anchor[:,None])
    delta=norm((y-x)-(target-anchor)[:,None])
    out=dict(forecast=avg(error),first=avg(prior),change_error=avg(delta),
             forecast_squared=avg(error**2),anchor_squared=avg(prior**2))
    # A constant correction can affect absolute errors only.
    reference=study.METHODS.index("prior")
    for name in ("learned","global","measured","borrowed","opposite","exact","learned-raw","raw-video"):
        np.testing.assert_allclose(out["change_error"][:,reference],
            out["change_error"][:,study.METHODS.index(name)],atol=1.e-10)
    return out


def load(root,phase,only):
    paths=sorted((root/"reuse"/phase).glob("*.npz"))
    if not paths or (phase=="held" and len(paths)!=96):
        raise ValueError("Incomplete set of goals")
    spec,_=study.plan(root)
    outcomes=root/("tested-"+phase)
    if not only and {v.name for v in outcomes.glob("*.npz")}!={p.name for p in paths}:
        raise ValueError("Incomplete simulator replay")
    parts=[]
    ids=[]
    for path in paths:
        base=root/"cross"/path.name
        reference=root/"retarget"/phase/path.name
        with np.load(path,allow_pickle=False) as f,np.load(base,allow_pickle=False) as b:
            a=dict(f)
            src={k:b[k] for k in ("commands","objects",*simulator.READ)}
            meta=json.loads(str(b["metadata"]))
        if str(a["source"])!=sha(base) or str(a["parent"])!=sha(reference) or str(a["spec"])!=spec:
            raise ValueError("Changed inputs")
        np.testing.assert_array_equal(a["methods"],study.METHODS)
        np.testing.assert_array_equal(a["pair"],study.old.PAIRED)
        values=prediction(src,a)
        job=""
        if not only:
            with np.load(outcomes/path.name,allow_pickle=False) as f:
                z=dict(f)
            if (str(z["requested"])!=sha(path) or str(z["source"])!=sha(base)
                    or str(z["spec"])!=spec or not bool(z["verified"])
                    or str(z["script"])!=sha(Path(simulator.__file__))):
                raise ValueError("Check the physical records")
            for k in ("methods","pair"):
                np.testing.assert_array_equal(z[k],a[k])
            for k in ("task","scene","call"):
                if z[k].item()!=meta[k]:
                    raise ValueError("Wrong episode")
            job=str(z["job"])
            values.update(previous.evaluate(src,a,z))
        ids.append((meta["task"],meta["scene"],meta["call"],job))
        parts.append(values)
    t,s,c,j=[np.array(v) for v in zip(*ids,strict=True)]
    if phase=="held":
        grid={(k,b,v) for k in study.old.NEW_TASKS for b in simulator.native.SEEDS for v in simulator.native.CALLS}
        if set(zip(t,s,c,strict=True))!=grid:
            raise ValueError("Require every held task and call")
    elif not set(t)<=set(study.old.ORIGINS):
        raise ValueError("Use only source episodes for pilot work")
    return spec,t,s,c,j,{k:np.stack([p[k] for p in parts]) for k in parts[0]}


def run(root,phase,only):
    spec,t,s,c,j,r=load(root,phase,only)
    units,w=group_matrix(t,s,t)
    n=len(units)
    stats={}
    tensor=np.stack(list(r.values()),axis=-1)
    boot=np.random.default_rng(412842).multinomial(n,np.ones(n)/n,size=study.old.DRAWS)/n
    for i,factor in enumerate(previous.SOURCES):
        pooled=np.einsum("sq,qkm->ksm",w,tensor[:,2*i:2*i+2].mean(1))
        values=dict(zip(study.METHODS,pooled,strict=True))
        for a,b in study.TESTS:
            values[a+"__minus__"+b]=values[a]-values[b]
        result={}
        for k,v in values.items():
            if phase=="held":
                draws=np.einsum("ds,sm->dm",boot,v)
                interval=np.percentile(draws,[2.5,97.5],axis=0).T.tolist()
            else:
                interval=[None]*len(r)
            result[k]={name:dict(mean=float(m),units=g.tolist(),interval=b)
                       for name,m,g,b in zip(r,v.mean(0),v.T,interval,strict=True)}
        stats[factor]=result
        print(factor,{k:round(result[k]["forecast"]["mean"],5) for k in study.METHODS})
    report=dict(spec=spec,units=units.tolist(),jobs=np.unique(j).tolist(),stats=stats)
    out=root/"reuse"/(phase+"-"+str(len(t))+("-forecast" if only else ""))
    out.with_suffix(".json").write_text(json.dumps(report,indent=1,allow_nan=False)+"\n")
    np.savez_compressed(out.with_suffix(".npz"),spec=spec,task=t,scene=s,call=c,methods=study.METHODS,**r)
    if not only:
        path=out.with_name(out.name+"-forecast.json")
        if path.exists():
            former=json.loads(path.read_text())
            if not all(former["stats"][z][k]["forecast"]==stats[z][k]["forecast"]
                       for z in previous.SOURCES for k in study.METHODS):
                raise ValueError("Original forecast score changed after replay")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("phase",choices=("source","held"))
    p.add_argument("--forecast",action="store_true")
    a=p.parse_args()
    run(a.root,a.phase,a.forecast)
