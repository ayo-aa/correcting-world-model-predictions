"""Test whether matched object motions in imagined frames add useful information.

The primary native experiment uses the previous readout configuration. This
follow-up uses task-specific image features and the same 16 evaluation trials.
Its estimates are exploratory. Simulator states supply scoring labels only.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from color_evidence import FIELDS, TRACK_TIMES, PROFILES
from native_panel import load_data
from native_readout import context, donor, flatten, lag, sample_weights, target, uncertainty, digest


def read_colors(p,root):
    rows=[]
    for k,meta in enumerate(p.meta):
        ix=p.group==k
        with np.load(root/(meta["name"]+".npz"),allow_pickle=False) as f:
            for name,arr in [("sampler",p["seed"][ix]),("call",p["call"][ix]),
                             ("fields",FIELDS),("profiles",PROFILES),("times",TRACK_TIMES)]:
                np.testing.assert_array_equal(f[name],arr)
            rows.append((f["obs"],f["pred"]))
    real,future=map(np.concatenate,zip(*rows))
    for z in [real,future]:
        assert z.shape==(len(p.group),len(TRACK_TIMES),len(PROFILES),2,3,len(FIELDS))
        assert np.isfinite(z).all()
    return real.astype(float),future.astype(float)


def project(xyz):
    """Project the known body origin into the cropped front camera for scoring."""
    eye=np.array([.15,.68,.48])
    target=np.array([.58,0.,.16])
    z=eye-target
    z=z/np.linalg.norm(z)
    x=np.cross([0.,0.,1.],z)
    x=x/np.linalg.norm(x)
    y=np.cross(z,x)
    R=np.array([x,y,z])
    local=np.einsum("...j,ij->...i",xyz-eye,R)
    assert (local[...,2]<0).all() and abs(np.linalg.det(R)-1)<1.e-8
    return np.array([207.5,111.5])-117./np.tan(np.deg2rad(35.))*local[...,:2]*[1.,-1.]/local[...,2:]


def labels(p,h):
    """The peg is blue. Stacking has three named movable objects in RGB order."""
    ix=np.array([[0,1,2] if t=="stack_three_blocks" else [0,0,0] for t in p.task])
    mask=np.array([[1,1,1] if t=="stack_three_blocks" else [0,0,1] for t in p.task],bool)
    rows=np.arange(len(p.group))[:,None]
    x=project(p["object0"][rows,ix])
    y=project(p["objects"][:,p.index(h)][rows,ix])
    return mask,x,y-x


def between(previous,current):
    visible=(previous[...,0]>0)&(current[...,0]>0)
    xy=np.where(visible[...,None],current[...,1:3]-previous[...,1:3],0.)
    area=np.where(visible,np.log1p(current[...,3])-np.log1p(previous[...,3]),0.)
    return np.concatenate([visible[...,None],xy,np.linalg.norm(xy,axis=-1,keepdims=True),
                           area[...,None]],axis=-1)


def features(p,obs,pred,h):
    """At decision time access the first real frame and the proposed future.

    Previous images become available at the next decision. Never include current
    observations after time zero in the prediction that they will be used to score.
    """
    hidx=TRACK_TIMES.index(h)
    first=obs[:,0]
    real=between(first,obs[:,hidx])
    dream=between(pred[:,0],pred[:,hidx])
    now=np.column_stack([flatten(first[...,:6]),flatten(first[...,7])])
    old=np.column_stack([lag(p,flatten(real)),lag(p,flatten(obs[:,hidx,...,:4]))])
    imagined=np.column_stack([flatten(dream),flatten(pred[:,hidx,...,:4]),
                                flatten(between(first,pred[:,0]))])
    residual=lag(p,flatten(between(pred[:,hidx],obs[:,hidx])))
    base=context(p,h)[1]["trees_H"]
    history=np.column_stack((base,now,old))
    donors=donor(p)
    previous=lag(p,flatten(dream))
    return dict(coarse=base,observations=history,
       future=np.column_stack((history,imagined)),
       feedback=np.column_stack((history,imagined,residual)),
       past_forecast=np.column_stack((history,imagined,previous)),
       wrong_feedback=np.column_stack((history,imagined,residual[donors])),
       wrong_forecast=np.column_stack((history,imagined[donors],residual[donors])))


def estimator(p,x,y,tr,ev):
    z=ExtraTreesRegressor(n_estimators=160,max_features=.65,min_samples_leaf=3,
                         random_state=92111,n_jobs=1)
    z.fit(x[tr],y*([1.,20.] if y.shape[1]==2 else 1.),sample_weight=sample_weights(p,tr))
    pred=z.predict(x[ev])
    return pred/([1.,20.] if y.shape[1]==2 else 1.)


def pixel_metrics(p,obs,pred,h,mask,x,delta):
    q=TRACK_TIMES.index(h)
    first=obs[:,0,0]
    end=obs[:,q,0]
    now=pred[:,0,0]
    fut=pred[:,q,0]
    def mean(x):
        return (mask*x).sum(1)/mask.sum(1)
    def err(v):
        return mean(np.linalg.norm(delta-v,axis=-1))
    dreal=between(first,end)
    dfuture=between(now,fut)
    shift=between(first,fut)
    return dict(still=err(0.),forecast=err(dfuture[...,1:3]),anchored=err(shift[...,1:3]),
                observed=err(dreal[...,1:3]),start_visible=mean(first[...,0]),
                start_accurate=mean((first[...,0]>0)&(np.linalg.norm(first[...,1:3]-x,axis=-1)<4)),
                observed_visible=mean(dreal[...,0]),forecast_visible=mean(dfuture[...,0]),
                visible_both=mean((dfuture[...,0]>0)&(dreal[...,0]>0)))


def summary(p,ev,metrics,pairs):
    groups=np.unique(p.group[ev])
    task=np.array([p.meta[g]["task"] for g in groups])
    seeds=np.array([p.meta[g]["scene"] for g in groups])
    means={k:np.array([v[p.group[ev]==g].mean() for g in groups]) for k,v in metrics.items()}
    rows={}
    for name in ["all",*np.unique(task)]:
        keep=(task==name) if name!="all" else np.ones(len(task),bool)
        values={k:float(v[keep].mean()) for k,v in means.items()}
        diffs={}
        for a,b in pairs:
            d=means[a][keep]-means[b][keep]
            diffs[a+"-"+b]=dict(delta=uncertainty(seeds[keep],d),improved=int(np.sum(d<0)))
        rows[name]=dict(episodes=int(keep.sum()),measures=values,comparisons=diffs)
    return rows,means


def evaluate(p,real,dream,h,profile,out):
    obs=real[:,:,profile]
    pred=dream[:,:,profile]
    tr=np.flatnonzero(p.split=="train")
    ev=np.flatnonzero(p.split=="eval")
    assert set(p.seed[ev]).isdisjoint(p.seed[tr])
    y=target(p,h)
    mask,x,delta=labels(p,h)
    raw=pixel_metrics(p,obs,pred,h,mask,x,delta)
    metrics={k:v[ev] for k,v in raw.items()}
    arrays=dict(group=p.group[ev],query=ev,true_motion_mm=y[ev],true_tracks=delta[ev],
                movable=mask[ev],**metrics)
    specs=features(p,obs,pred,h)
    x2=np.where(mask[...,None],delta,0.).reshape(len(mask),-1)
    for k,f in specs.items():
        val=estimator(p,f,y[tr],tr,ev)
        arrays[k]=val
        metrics["mm_"+k]=np.abs(val[:,0]-y[ev,0])
        metrics["brier_"+k]=(val[:,1]-y[ev,1])**2
        if k in ("observations","feedback","future","wrong_forecast","wrong_feedback"):
            z=estimator(p,f,x2[tr],tr,ev).reshape(-1,3,2)
            arrays[k+"_track"]=z
            d=np.linalg.norm(z-delta[ev],axis=-1)
            metrics["px_"+k]=(d*mask[ev]).sum(1)/mask[ev].sum(1)
    pairs=[("forecast","still"),("anchored","still"),("observed","still")]
    for k in ("mm_","px_","brier_"):
        pairs.extend([(k+a,k+b) for a,b in [("feedback","observations"),("future","observations"),
              ("feedback","future"),("feedback","wrong_forecast"),("feedback","wrong_feedback")]])
    pairs.extend([("mm_observations","mm_coarse"),("mm_feedback","mm_past_forecast")])
    results,episode=summary(p,ev,metrics,pairs)
    out.mkdir(parents=True,exist_ok=False)
    (out/"results.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    np.savez_compressed(out/"predictions.npz",**arrays)
    with (out/"episodes.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["episode",*episode])
        for i,g in enumerate(np.unique(p.group[ev])):
            w.writerow([p.meta[g]["name"],*[v[i] for v in episode.values()]])
    print("Done",h,profile,results["all"]["comparisons"]["mm_feedback-mm_observations"],
          results["all"]["comparisons"]["forecast-still"],flush=True)
    return results


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("root",type=Path)
    a.add_argument("out",type=Path)
    a.add_argument("--horizons",type=int,nargs="+",default=[12,18,6,3])
    a.add_argument("--profiles",type=int,nargs="+",default=[0,1])
    args=a.parse_args()
    p=load_data(args.root/"audit")
    real,dream=read_colors(p,args.root/"colors")
    code={s:digest(Path(__file__).with_name(s)) for s in
          ["native_panel.py","native_readout.py","image_tracks.py","color_evidence.py"]}
    args.out.mkdir(exist_ok=True,parents=True)
    cfg=args.out/"protocol.json"
    if cfg.exists():
        if json.loads(cfg.read_text())!=code:
            raise ValueError("Changed implementation")
    else:
        cfg.write_text(json.dumps(code,indent=2)+"\n")
    for h in args.horizons:
        for j in args.profiles:
            evaluate(p,real,dream,h,j,args.out/f"h{h}-profile{j}")


if __name__=="__main__":
    main()
