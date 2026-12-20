"""Learn an action effect from experiments with known selection probabilities."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

import choose_study as parent
from continuation_learning import forest
from partial_execution import sha
from response_score import stable_mix
import randomized_practice as policy
import grip_pairs as g

BASE=parent.base
SEEDS=parent.SEEDS
LEVELS=parent.LEVELS
METHODS=("plain","offset","weighted")
PAIRS=tuple((k+"-"+a,"random-"+a) for k in policy.ROUTES if k!="random" for a in METHODS)
PAIRS+=tuple((k+"-"+a,k+"-plain") for k in policy.ROUTES for a in METHODS if a!="plain")
PAIRS+=tuple(("cross-"+a,k+"-"+a) for k in policy.ROUTES if k not in ("random","cross") for a in METHODS)
PAIRS+=tuple((k+"-"+a,"random-plain") for k in policy.ROUTES if k!="random" for a in METHODS if a!="plain")
PAIRS+=tuple((k+"-plain","legacy-"+k) for k in ("fixed","likely","transfer"))


def plan(root):
    folder=root/"feedback/randomized"
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/"protocol.json"
    cfg=dict(parent=parent.plan(root),code=sha(__file__),
        modules={name:sha(Path(__file__).with_name(name)) for name in
                 ("randomized_practice.py","choose_practice.py","grip_pairs.py","continuation_learning.py")},
        seeds=SEEDS,trees=g.TREES,selection_trees=policy.TREES,levels=LEVELS,
        routes=policy.ROUTES,methods=METHODS,comparisons=PAIRS,
        fraction=policy.FRACTION,schedule=[policy.INITIAL,policy.BLOCK],
        design="One matched grip pair per source episode. Use 16 random episodes, then choose with "
               "equal probability between a uniform draw and a uniform draw among the strongest "
               "scores in each episode. Keep the previous assignment and ordering of episodes.",
        selection="Compare prediction of large changes, disagreement, covariance and expected predictive "
                  "information using tree forecasts. Average over other episodes, or only the other task. "
                  "For the latter compare using video and shuffling previous labels for the selector.",
        factors="Compare the same exposed labels with ordinary regression, a scalar change to probability "
                "or inverse probability weighting of both event and displacement training. The scalar "
                "matches a practice frequency estimated using previous forecasts and measured errors. "
                "All fitted changes use only selected outcomes. Missing pairs receive no retry.",
        primary="Small grip adjustment. Compare the cross-task information rule with weighted fitting to "
                "uniform practice on mean squared probability error. Compare the same training examples "
                "with and without weights. Require improved transfer over random for a positive claim.",
        other="Reproduce the original uniform selections and forecasts. Compare plain mixed coverage "
              "with deterministic acquisition on the original fixed, likely and covariance rules. "
              "Assess 3D effect error and directional progress for later goals, then full grip changes.",
        caution="Use both familiar tasks for development. Restrict transfer evaluation to 16 other tasks. "
                "Resample whole tasks or matched source layouts and practice assignments.")
    raw=json.dumps(cfg,indent=2,sort_keys=True)+"\n"
    if not path.exists():
        path.write_text(raw)
    if path.read_text()!=raw:
        raise ValueError("Changed randomized selection study")
    return sha(path)


def gather(root,level,train,camera,table,spec):
    folder=root/"feedback/randomized"/level
    folder.mkdir(exist_ok=True)
    out=folder/"records.npz"
    kind=LEVELS[level]
    old_path=root/"feedback/choose"/level/"exposure.npz"
    with np.load(old_path,allow_pickle=False) as d:
        np.testing.assert_array_equal(d["seeds"],SEEDS)
        if str(d["design"])!=parent.plan(root):
            raise ValueError("Prior exposure design changed")
        original=d["random"]
    if not out.exists():
        collected={}
        for j,seed in enumerate(SEEDS):
            for name in policy.ROUTES:
                visits=[]
                def reader(rows,idx):
                    if idx!=kind or np.isin(rows,visits).any() or len(rows)!=policy.BLOCK:
                        raise ValueError("Unexpected pair")
                    visits.extend(rows.tolist())
                    selected,_,y=g.read(camera,rows,np.full(len(rows),idx))
                    return selected,y
                observed=policy.acquire(table,train["task"],train["scene"],seed,kind,name,reader)
                np.testing.assert_array_equal(observed.rows,np.asarray(visits))
                cases=np.stack([observed.rows,observed.valid],axis=1)
                n=64 if name=="random" else policy.INITIAL
                np.testing.assert_array_equal(cases[:n],original[j,:n])
                for key,x in vars(observed).items():
                    collected.setdefault(name+"_"+key,[]).append(x)
            print(level,seed,flush=True)
        with out.open("xb") as f:
            np.savez_compressed(f,spec=spec,source=sha(old_path),kind=kind,seeds=SEEDS,
                                **{k:np.stack(v) for k,v in collected.items()})
    with np.load(out,allow_pickle=False) as d:
        if str(d["source"])!=sha(old_path) or str(d["spec"])!=spec or int(d["kind"])!=kind:
            raise ValueError("Changed choices")
        np.testing.assert_array_equal(d["seeds"],SEEDS)
        result={}
        for name in policy.ROUTES:
            arrays={k:d[name+"_"+k] for k in policy.Observed.__annotations__}
            result[name]=[policy.Observed(**{k:v[i] for k,v in arrays.items()}) for i in range(len(SEEDS))]
    return result,sha(out)


def estimate(train,t,camera,kind,log,seed,menu):
    rows,j,y=g.read(camera,log.rows,np.full(len(log.rows),kind))
    np.testing.assert_array_equal(rows,log.rows[log.valid])
    event,change,_=g.response(y,t.orientation[rows,j],t.alternative[rows,j])
    np.testing.assert_array_equal(event,log.event[log.valid])
    w=BASE.f.weights(train["task"],train["scene"],rows)
    wbar=stable_mix(train["task"],train["scene"],len(t.core))
    iw=log.ratio()[log.valid]
    x=t.core[rows,j]
    unobserved=t.core[:,kind]
    out={}
    target=log.frequency()
    for method,weight in (("plain",w),("weighted",w*iw)):
        net=forest(seed,g.TREES).fit(x,event.astype(float),sample_weight=weight)
        p=g.predict(net,menu.core)
        response=forest(seed,g.TREES).fit(x,change,sample_weight=weight)
        delta=g.predict(response,menu.core)*menu.orientation[...,None]
        out[method]=(np.where(menu.orientation==0.,0.,p.clip(0.,1.)),delta)
        if method=="plain":
            population=net.predict(unobserved).clip(0.,1.)
            adjust=policy.shifted(population,wbar,target)
            out["offset"]=(np.where(menu.orientation==0.,0.,np.clip(p+adjust,0.,1.)),delta)
            np.testing.assert_allclose(np.sum(wbar*np.clip(population+adjust,0.,1.)),target,atol=1.e-9)
    info=[len(rows),iw.sum()**2/np.sum(iw*iw),event.mean(),target,np.sum(wbar*population),adjust,
          log.event[policy.INITIAL:].sum()/log.valid[policy.INITIAL:].sum()]
    return out,info


def score(root,phase,level,b,t,z,large,observations,digest,spec):
    kind=LEVELS[level]
    q=BASE.f.gentle_data.dataset(root,phase,large) if level=="low" else large
    if set(q["scene"])&set(b["scene"]) or set(b["split"])!={"train"}:
        raise ValueError("Use separate evaluation episodes")
    target=g.inputs(BASE.f.audit.proposal(q))
    truth=BASE.vector(q["displacement"])
    event=BASE.mm(truth)>g.LIMIT
    old=root/"feedback/choose"/level/(phase+".npz")
    with np.load(old,allow_pickle=False) as prev:
        for k in ("cell","task","scene","call"):
            np.testing.assert_array_equal(prev[k],q[k])
        np.testing.assert_array_equal(prev["seeds"],SEEDS)
        if str(prev["protocol"])!=parent.plan(root):
            raise ValueError("Prior study changed")
        previous={k:prev[k] for k in ("random","fixed","likely","transfer")}
    groups={}
    motion={}
    notes={}
    arrays={}
    for name,logs in observations.items():
        notes[name]=[]
        for i,(seed,obs) in enumerate(zip(SEEDS,logs,strict=True)):
            out,summary=estimate(b,t,z,kind,obs,seed,target)
            notes[name].append(summary)
            if name=="random":
                np.testing.assert_array_equal(previous[name][i],out["plain"][0])
                np.testing.assert_allclose(out["plain"][0],out["weighted"][0],atol=1.e-12)
            for m,(p,delta) in out.items():
                k=name+"-"+m
                groups.setdefault(k,[]).append(BASE.event_score(event,p))
                arrays.setdefault(k,[]).append(p)
                if m!="offset":
                    motion.setdefault(k,[]).append(BASE.estimate_score(truth,delta))
                    arrays.setdefault(k+"-xyz",[]).append(delta)
        print(phase,level,name,flush=True)
    for name,p in previous.items():
        if name!="random":
            groups["legacy-"+name]=[BASE.event_score(event,a) for a in p]
    stats,units=BASE.f.audit.aggregate(q,groups,len(SEEDS),PAIRS)
    distance,ids=BASE.f.audit.aggregate(q,motion,len(SEEDS),
        tuple((a,b) for a,b in PAIRS if a in motion and b in motion))
    np.testing.assert_array_equal(units,ids)
    result=dict(spec=spec,units=units.tolist(),seeds=SEEDS,exposure=digest,previous=sha(old),
             frequency_columns=["valid","effective","seen","estimate","fit","shift","later"],
             training=notes,probability=stats,motion=distance)
    dest=root/"feedback/randomized"/level/phase
    dest.with_suffix(".json").write_text(json.dumps(result,indent=1,allow_nan=False)+"\n")
    np.savez_compressed(dest.with_suffix(".npz"),spec=spec,exposure=digest,seeds=SEEDS,
        **{k:q[k] for k in ("cell","task","scene","call")},**{k:np.stack(v) for k,v in arrays.items()})
    print(phase,level,{k:round(stats[k+"-weighted"]["brier"]["mean"],4) for k in policy.ROUTES},flush=True)


def run(root,phase,level):
    spec=plan(root)
    print("Randomized study",spec,flush=True)
    if phase=="plan":
        return
    b,z=BASE.f.design.training(root,64)
    t=g.inputs(BASE.f.audit.proposal(b))
    observations,digest=gather(root,level,b,z,t,spec)
    if phase=="assign":
        return
    _,_,large=BASE.f.data(root,phase)
    if phase=="held" and (len(large["scene"])!=384 or len(set(large["task"]))!=16):
        raise ValueError("Wait for the complete transfer comparison")
    score(root,phase,level,b,t,z,large,observations,digest,spec)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("phase",choices=("plan","assign","pilot","source","held"))
    ap.add_argument("--level",choices=tuple(LEVELS),default="low")
    args=ap.parse_args()
    run(args.root,args.phase,args.level)
