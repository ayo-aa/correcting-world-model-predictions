"""Use an intermediate camera reading to forecast only the unobserved movement.

All training targets are color tracks. The tester withholds all future images
and positions until a forecast is complete. The same first reading is available
to each controller that uses feedback. The evaluator separately scores the
absolute endpoint and the change from the actual intermediate physical state.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
import reliability_contents as base
from practice_effect import screen_paths
from reuse_error import FOLDS, fit_anchor, reading
from carry_error import RESET_GAIN
from carry_score import loss
from reliability_contrast import endpoints
from reliability_transfer import concatenate, branch
from cross_score import plan as sampling
from color_evidence import describe
from loop_plan import NEW_TASKS, ORIGINS, sha

WINDOWS = ((1,2),(0,2),(0,1))
OUTPUTS = ("original","anchor","reset","fit","static","arm","video","direct",
           "observed","error","visual","both")
TESTS = (("anchor","original"),("reset","anchor"),("fit","anchor"),("error","observed"),
         ("visual","observed"),("both","observed"),("observed","direct"),("observed","anchor"),
         ("observed","static"),("error","anchor"),("error","direct"),("error","static"),
         ("error","arm"),("both","error"))


def plan(root):
    out=root/"timing"
    out.mkdir(exist_ok=True)
    cfg=dict(parent=base.plan(root), source=sha(__file__), sampling=sampling(root/"cross-audit"),
        windows=WINDOWS, steps=base.TIMES, coefficient=RESET_GAIN, folds=FOLDS, methods=OUTPUTS,
        tests=TESTS,primary="Estimate remaining projected motion between commands 9 and 15. "
                  "Compare predictors with the same observed movement and with the earlier "
                  "geometry prediction error added. Record absolute errors separately.",
        measurements="Before either outcome, make a displacement forecast with initial cameras and "
                  "proposed commands. An intermediate reading gives displacement from the initial frame. "
                  "Anchor the remaining motion to that reading. For direct learning, supply initial "
                  "geometry, observed motion and color information, then append signed forecast errors.",
        constraints="Form training errors with four layout folds. Use no simulator state targets for fitting. "
                  "Compare 16 source evaluation episodes and later the remaining 16 tasks, four samples "
                  "per decision, without reusing the repeat as an additional evaluation sample.",
        inference="Average over named colors, samples, decisions and layouts in each task. Resample "
                  "whole paired layouts on the familiar tasks and whole tasks on the transfer study.")
    p=out/"tail-plan.json"
    text=json.dumps(cfg,indent=2,sort_keys=True)+"\n"
    if not p.exists():
        p.write_text(text)
    if p.read_text()!=text:
        raise ValueError("Changed forecast sequence")
    return sha(p)


def predict(model,x):
    return model.predict(x.reshape(-1,x.shape[-1])).reshape(*x.shape[:2],2)


def prepare(x, start, movie):
    geometry=base.inputs(x,start,movie)["geometry"]
    palm,tip,grip,_=screen_paths(x["palm"], x["commands"][:,None,:15])
    hand=tip[:,0,np.array(base.TIMES)-1]-palm[:,None]
    video,visible=base.change(start,movie)
    return dict(geometry=geometry,hand=hand,grip=grip,video=video,imagined=visible,start=start,palm=palm)


def state(query, observed, earlier, i):
    n=len(observed)
    if observed.shape!=(n,3,8) or earlier.shape!=(n,3,2):
        raise ValueError("One intermediate camera frame is required")
    change,seen=reading(query["start"],observed)
    error=(change-earlier)*seen[...,None]
    ok=seen & query["imagined"][:,i]
    visual=(change-query["video"][:,i])*ok[...,None]
    raw=np.concatenate([query["geometry"],observed,change,seen[...,None]],-1)
    def attach(*args):
        return np.concatenate((raw,*args),-1)
    x=dict(direct=query["geometry"],observed=raw,error=attach(error),
           visual=attach(visual),both=attach(error,visual))
    return x,change,seen,error


def fit_one(x,w,values,mask):
    return fit_anchor(x,mask,values,w)


@dataclass
class Fit:
    forecasts: tuple
    learners: dict
    alpha: dict

    def run(self, query, observed, i, j):
        """Provide only the intermediate camera measurement and known proposal."""
        if (i,j) not in WINDOWS or set(query)!={"geometry","hand","grip","video","imagined","start","palm"}:
            raise ValueError("Unexpected horizon or field")
        initial=query["start"][...,0:1]>0.
        early=predict(self.forecasts[i],query["geometry"])*initial
        end=predict(self.forecasts[j],query["geometry"])*initial
        x,change,seen,error=state(query,observed,early,i)
        actual=np.where(seen[...,None],change,early)
        nominal=end-early
        p=query["start"][...,1:3]
        size=np.clip(2.*np.linalg.norm(query["start"][...,4:6],axis=-1),4.,21.)
        close=np.linalg.norm(query["palm"][:,None]-p,axis=-1)<=size+5.
        motion=query["hand"][:,j]-query["hand"][:,i]
        gate=close&(query["grip"][:,None]>.32)&initial[...,0]
        arm=np.broadcast_to(motion[:,None],early.shape)*gate[...,None]
        video=query["video"][:,j]-query["video"][:,i]
        video*=query["imagined"][:,i,:,None] & query["imagined"][:,j,:,None]
        remaining=dict(original=nominal,anchor=nominal,reset=nominal+(RESET_GAIN-1.)*error,
                       fit=nominal+self.alpha[i,j]*error,static=np.zeros_like(nominal),arm=arm,video=video)
        for key,model in self.learners[i,j].items():
            remaining[key]=predict(model,x[key])*initial
        absolute={k:actual+v for k,v in remaining.items()}
        absolute["original"]=end
        np.testing.assert_allclose(absolute["anchor"],end+error,atol=1.e-10)
        np.testing.assert_allclose(absolute["reset"],end+RESET_GAIN*error,atol=1.e-10)
        return remaining, absolute


def train(training, raw):
    start,movie,after=raw
    if set(training["split"])!={"train"} or len(start)!=1021:
        raise ValueError("Require all 64 training recordings")
    query=prepare(base.permitted(training),start,movie)
    w=base.weights(training)
    y,ok=base.change(start,after)
    z=query["geometry"]
    estimates=np.zeros_like(y)
    models=[]
    for j in range(3):
        models.append(fit_one(z,w,y[:,j],ok[:,j]))
        for fold in range(FOLDS):
            r=training["scene"]%FOLDS==fold
            f=fit_one(z[~r],w[~r],y[~r,j],ok[~r,j])
            estimates[r,j]=predict(f,z[r])*(start[r,:,0:1]>0.)
    fit={}
    alpha={}
    for i,j in WINDOWS:
        x,change,seen,error=state(query,after[:,i],estimates[:,i],i)
        valid=ok[:,i]&ok[:,j]
        target=y[:,j]-change
        residual=target-(estimates[:,j]-estimates[:,i])
        weight=valid*w[:,None]
        denom=np.sum(weight*(error*error).sum(-1))
        if not denom>0.:
            raise ValueError("Need informative earlier errors")
        alpha[i,j]=float(np.sum(weight*(residual*error).sum(-1))/denom)
        fit[i,j]={k:fit_one(z,w,target,valid) for k,z in x.items()}
        print(base.TIMES[i],base.TIMES[j],valid.sum(),alpha[i,j],flush=True)
    return Fit(tuple(models),fit,alpha)


def collect(root,held):
    tasks=NEW_TASKS if held else ORIGINS
    files=sorted((root/"cross").glob("*.npz"))
    paths=[p for p in files if p.name.split("-")[0] in tasks]
    if not paths or (held and (len(paths)!=96 or len(files)!=108)):
        raise ValueError("Wait for all 108 recordings for transfer")
    inputs=[]
    items=[]
    spec=sampling(root/"cross-audit")
    for path in paths:
        x=branch(path,root/"cross-audit",spec)
        inputs.append({k:v[:4] for k,v in x.items()})
        with np.load(path,allow_pickle=False) as f:
            start=np.repeat(describe(f["initial_camera"])[None,0,0],4,axis=0)
            movie=np.stack([[describe(q)[0,0] for q in p[:3]] for p in f["imagined"][:4]])
            observations=np.stack([[describe(q)[0,0] for q in p[:6:2]] for p in f["observed"][:4]])
            y,mm,mask=endpoints(f["positions"],f["objects"])
            items.append((start,movie,observations,y[:4],mm[:4],np.broadcast_to(mask,y[:4].shape[:-1])))
    d=concatenate(inputs)
    rows=tuple(np.concatenate(s) for s in zip(*items,strict=True))
    return d,rows[:3],rows[3:]


def report(root, phase, model, study, raw, targets, spec):
    start,movie,after=raw
    truth,_,mask=targets
    query=prepare(base.permitted(study),start,movie)
    task,scene=study["task"],study["scene"]
    unit=scene if phase in ("eval","pilot") else task
    names,w=base.group_matrix(task,scene,unit)
    rec=dict(task=task,scene=scene,call=study["call"],truth=truth,mask=mask)
    report=dict(protocol=spec,units=names.tolist(),n=len(task),measurements={})
    for i,j in WINDOWS:
        t=f"{base.TIMES[i]}-{base.TIMES[j]}"
        remaining,absolute=model.run(query,after[:,i],i,j)
        for field,pred,y in (("tail",remaining,truth[:,j]-truth[:,i]),("end",absolute,truth[:,j])):
            key=t+"-"+field
            if set(pred)!=set(OUTPUTS):
                raise ValueError("Missing methods")
            r={k:loss(v,y,mask[:,j]) for k,v in pred.items()}
            for a,b in TESTS:
                r[a+"__minus__"+b]={k:v-r[b][k] for k,v in r[a].items()}
            result=base.summarize(r,w,phase in ("eval","held"))
            rec[key]=np.stack([pred[k] for k in OUTPUTS])
            report["measurements"][key]=dict(slope=model.alpha[i,j],scores=result)
            print(phase,key,[round(result[k]["error"][0],4) for k in OUTPUTS],flush=True)
    name=phase+"-"+str(len(task)//4) if phase=="source" else phase
    p=root/"timing"/("tail-"+name)
    p.with_suffix(".json").write_text(json.dumps(report,allow_nan=False,indent=1)+"\n")
    np.savez_compressed(p.with_suffix(".npz"),spec=spec,outputs=OUTPUTS,**rec)


def run(root,phases):
    spec=plan(root)
    if phases==["plan"]:
        return
    full=base.source(root)
    train_set=base.part(full,"train")
    model=train(train_set,base.read(root,train_set,0,False)[0])
    for phase in phases:
        if phase in ("pilot","eval"):
            d=base.part(full,phase)
            raw,labels=base.read(root,d,0,True)
        else:
            d,raw,labels=collect(root,phase=="held")
        report(root,phase,model,d,raw,labels,spec)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("phases",nargs="+",choices=("plan","pilot","eval","source","held"))
    a=p.parse_args()
    run(a.root,a.phases)
