"""Use the start of one H100 command replay to calibrate a different task.

A recording supplies actions and its original stopping time. The simulator
executes them without camera feedback. The arm trajectory command stays frozen.
The controller sets a single multiplier before it receives the target actions.
The simulator's success flag latches after the required hold. Only the first
success matters here. The archived latched flags cannot test subsequent holds.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from grip_replay import FIT, WORLDS, ALPHA, NOMINAL, UNCHANGED, MEASURES
from surface_analysis import bootstrap, sha

LENGTH=96
TASKS=("peg_in_hole_6mm","stack_three_blocks")
TEST=list(range(len(FIT),len(WORLDS)))
COMMON=np.array(ALPHA)


def read(root):
    records={}
    for path in sorted(root.glob("*.npz")):
        with np.load(path,allow_pickle=False) as f:
            for k,v in [("worlds",WORLDS),("alpha",ALPHA),("measures",MEASURES)]:
                np.testing.assert_array_equal(f[k],v)
            assert float(f["max_state_error"])==0.
            assert f["sensor"].shape==(len(WORLDS),len(f["request"])+1,4)
            assert len(f["request"])>=LENGTH
            task=str(f["task"])
            seed=int(f["seed"])
            r=f["results"]
            assert np.array_equal(r[:,:,0]>0,r[:,:,1]>0)
            assert np.all(r[:,:,5]==0) and np.isfinite(r).all()
            key=task,seed
            if key in records: raise RuntimeError("Duplicate task and layout")
            records[key]=dict(task=task,seed=seed,split=str(f["split"]),
                     req=f["request"][:LENGTH].astype(float),
                     sensor=f["sensor"][:,1:LENGTH+1,-1].astype(float),
                     outcome=r[:,:,0]>0,checks=r[:,UNCHANGED,8].sum(),
                     ticks=len(f["request"]),fail=r[:,:,3:6],fingerprint=str(f["start_hash"]))
    assert len(records)==88
    for a,b in [(0,1),(1,0)]:
        assert {s for t,s in records if t==TASKS[a]}=={s for t,s in records if t==TASKS[b]}
    return records


def design(q):
    # A small linear model for the transient relation between command and closure.
    q=np.clip(q,0,1)
    return np.stack([np.pad(q,(j,0))[:len(q)] for j in range(5)],axis=1)


def small_signal(X):
    # Estimate response before high commands saturate the fingers on an object.
    return (X.max(1)<=.155)&(X.max(1)>=.012)


def fit_nominal(source):
    inputs=np.vstack([design(r["req"]) for r in source])
    finger=np.concatenate([r["sensor"][NOMINAL] for r in source])
    k=small_signal(inputs)
    coef=np.linalg.lstsq(np.column_stack((np.ones(k.sum()),inputs[k])),finger[k],rcond=None)[0]
    return coef


def extract(req,sensor,coef):
    X=design(req)
    v=small_signal(X)
    ideal=np.einsum("ij,j->i",X,coef[1:])
    n=sensor.shape[0]
    if v.sum()<3 or (ideal[v]**2).sum()<1.e-6:
        return np.ones(n),np.zeros((n,11)),v.sum()
    actual=sensor-coef[0]
    ratio=(actual[:,v]*ideal[v]).sum(1)/(ideal[v]**2).sum()
    per=actual[:,v]/np.maximum(ideal[v],.004)
    q=np.quantile(per,[.10,.25,.50,.75,.90],axis=1).T
    err=sensor-(ideal+coef[0])
    x=np.column_stack([ratio,q,np.mean(err[:,v],axis=1),np.std(err[:,v],axis=1),
                          np.max(sensor,axis=1),np.mean(sensor,axis=1),np.median(err,axis=1)])
    return ratio.clip(.6,1.4),x,int(v.sum())


def inverse(estimate):
    return np.argmin(np.abs(np.asarray(estimate)[...,None]*COMMON-1.),axis=-1)


def prefer_identity(values):
    order=np.argsort(np.abs(COMMON-1.),kind="stable")
    return order[np.argmax(np.asarray(values)[...,order],axis=-1)]


def fit(records,source):
    # Every learned rule fits on the source task only. The target outcomes
    # and target motions are unavailable, including those from training layouts.
    train=[r for r in records.values() if r["task"]==source and r["split"]=="train"]
    assert len(train)==32
    coef=fit_nominal(train)
    x=np.vstack([extract(r["req"],r["sensor"][:len(FIT)],coef)[1] for r in train])
    y=np.tile(np.array(FIT)[:,1],len(train))
    hits=np.vstack([r["outcome"][:len(FIT)] for r in train])
    assert len(y)==len(x)==len(hits)==32*9
    def reg(z):
        m=ExtraTreesRegressor(n_estimators=160,min_samples_leaf=7,max_features=.85,
                               random_state=709815,n_jobs=1)
        return m.fit(x,z)
    fixed=prefer_identity(hits.mean(0))
    return coef,reg(y),reg(hits.astype(float)),int(fixed)


def plan(records):
    decisions=[]
    for task in TASKS:
        other=TASKS[1-TASKS.index(task)]
        coef,model,direct,fixed=fit(records,task)
        support=[r for r in records.values() if r["task"]==task and r["split"]=="eval"]
        assert len(support)==8
        for rec in support:
            seed=rec["seed"]
            measured,x,k=extract(rec["req"],rec["sensor"],coef)
            learned=model.predict(x)
            # The opposite-gain control keeps friction, task and scene constant.
            unrelated=np.arange(len(WORLDS))
            unrelated[TEST]=np.array(TEST)[[1,0,3,2]]
            choices=dict(raw=np.full(len(x),UNCHANGED),constant=np.full(len(x),fixed),
                       physical=inverse(measured),supervised=inverse(learned),
                       direct=prefer_identity(direct.predict(x)),
                       stale=inverse(measured[unrelated]),known_gain=inverse(np.array(WORLDS)[:,1]))
            decisions.append(dict(source=task,target=other,seed=seed,n=int(k),ratio=measured,
                           pred=learned,choices=choices,coef=coef))
    return decisions


def evaluate(records,decisions,folder):
    names=list(decisions[0]["choices"])
    ids=[(d["target"],d["seed"]) for d in decisions]
    assert len(set(ids))==len(ids)==16
    seed=np.asarray([s for t,s in ids])
    task=np.asarray([t for t,s in ids])
    assert all(records[k]["split"]=="eval" for k in ids)
    y=np.stack([records[k]["outcome"] for k in ids])
    ix=np.arange(len(y))[:,None],np.arange(len(WORLDS))[None,:]
    choices={k:np.stack([d["choices"][k] for d in decisions]) for k in names}
    hit={k:y[(*ix,v)] for k,v in choices.items()}
    assert np.array_equal(hit["raw"],y[:,:,UNCHANGED])
    est=np.stack([d["ratio"] for d in decisions])
    supervised=np.stack([d["pred"] for d in decisions])
    worlds=np.array(WORLDS)
    sections={"transfer":TEST,"nominal":[NOMINAL],"known_regimes":list(range(len(FIT)))}
    for h in TEST:sections[f"intervention_{h}"]=[h]
    sections["weaker"]=[i for i in TEST if WORLDS[i][1]<1]
    sections["stronger"]=[i for i in TEST if WORLDS[i][1]>1]
    result={}
    for label,indices in sections.items():
        metric={}
        for t in ["all",*TASKS]:
            keep=(task==t) if t!="all" else np.ones(len(task),bool)
            filt=np.ix_(np.where(keep)[0],indices)
            raw=hit["raw"][filt]
            q=y[filt]
            rows={}
            for k in names:
                v=hit[k][filt]
                delta=(v.astype(float)-raw).mean(1)
                rows[k]=dict(success=int(v.sum()),rescued=int((v&~raw).sum()),
                   broken=int((~v&raw).sum()),difference=bootstrap(seed[keep],delta),
                   settings=np.bincount(choices[k][filt].ravel(),minlength=len(ALPHA)).tolist())
            change=(hit["physical"][filt].astype(float)-hit["constant"][filt]).mean(1)
            metric[t]=dict(methods=rows,trials=int(raw.size),possible=int(q.any(-1).sum()),
                           all_five=q.sum((0,1)).tolist(),physical_vs_fixed=bootstrap(seed[keep],change),
                           measured_gain_mae=float(np.abs(est[filt]-worlds[indices,1]).mean()),
                           supervised_gain_mae=float(np.abs(supervised[filt]-worlds[indices,1]).mean()),
                           correct_multiplier=int(np.sum(choices["physical"][filt]==choices["known_gain"][filt])))
        result[label]=metric
    report=dict(length=LENGTH,controls=list(ALPHA),worlds=WORLDS,interpolated=TEST,
                trials=len(records)*len(ALPHA)*len(WORLDS),
                replay_ticks=sum(r["ticks"] for r in records.values())*len(ALPHA)*len(WORLDS),
                effective_contact_checks=int(sum(r["checks"] for r in records.values())),
                baseline_success=[sum(int(r["outcome"][NOMINAL,UNCHANGED]) for r in records.values()
                                    if r["task"]==t) for t in TASKS],
                invalid_totals=np.sum([r["fail"] for r in records.values()],axis=(0,1,2)).tolist(),
                verified=len(records),assessment=result)
    with (folder/"paired.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["source","target","scene","regime","pad","gain","samples","estimate",
                    "learned","method","alpha","success"])
        for i,d in enumerate(decisions):
            for j,(pad,gain) in enumerate(WORLDS):
                for k in names:
                    w.writerow([d["source"],d["target"],d["seed"],j,pad,gain,d["n"],est[i,j],
                            supervised[i,j],k,ALPHA[choices[k][i,j]],int(hit[k][i,j])])
    (folder/"results.json").write_text(json.dumps(report,allow_nan=False,indent=2)+"\n")
    for k in ["transfer","nominal","weaker","stronger"]:
        print(k,result[k]["all"]["trials"],[(a,b["success"]) for a,b in result[k]["all"]["methods"].items()])
    print("Calibrated",result["transfer"]["all"]["methods"]["physical"])
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    records=read(a.root)
    choices=plan(records)
    a.out.mkdir(exist_ok=False,parents=True)
    cfg=dict(code=sha(__file__),length=LENGTH,
         decisions=[dict(source=r["source"],target=r["target"],seed=r["seed"],coef=r["coef"].tolist(),
         choices={k:j.tolist() for k,j in r["choices"].items()}) for r in choices])
    (a.out/"plan.json").write_text(json.dumps(cfg,indent=2,allow_nan=False)+"\n")
    evaluate(records,choices,a.out)


if __name__=="__main__":
    main()
