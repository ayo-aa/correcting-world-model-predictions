"""Repeat the mixture comparison with new assignments and changing coverage.

Use one set of random numbers per assignment for all five policies. Increasing
the share of the fixed policy only replaces earlier uniform choices. Preserve
each episode once and use exactly the two measured exposures from its chosen
position. Separate camera supervision from privileged simulation controls.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

import randomized_score as parent
from choose_practice import order, INITIAL
from randomized_practice import TOL
from continuation_learning import forest
from partial_execution import sha
from response_score import stable_mix
import grip_pairs as grip

BASE=parent.BASE
PERCENT=(0,25,50,75,100)
SEEDS=tuple(map(int,np.random.default_rng(2051701).choice(np.arange(11_000_000,18_000_000),96,replace=False)))
READINGS=("camera","exact")
COMPARISONS=tuple((r+str(u),r+str(v)) for r in READINGS for u,v in
                    ((50,100),(50,0),(100,0),(25,0),(75,0)))
MARKERS=(2.5,5.,10.)


def select(task,scene,utility,seed):
    if not np.isfinite(utility).all() or utility.shape!=task.shape:
        raise ValueError("Invalid fixed scores")
    groups,tie,_=order(task,scene,seed)
    uniform=np.array([g[tie[g].argmax()] for g in groups])
    fixed=[]
    for g in groups:
        q=g[utility[g]>=utility[g].max()-TOL]
        fixed.append(q[tie[q].argmax()])
    u=np.random.default_rng([seed,18173]).random(len(groups))
    u[:INITIAL]=2.
    return np.stack([np.where(u<part/100.,fixed,uniform) for part in PERCENT])


def verify(root,b,utility):
    """Confirm deterministic, mixed and uniform choices for the original orders."""
    with np.load(root/"feedback/choose/low/exposure.npz") as a,np.load(
        root/"feedback/randomized/low/records.npz") as z:
        for i,seed in enumerate(parent.SEEDS):
            x=select(b["task"],b["scene"],utility,seed)
            np.testing.assert_array_equal(a["random"][i,:,0],x[0])
            np.testing.assert_array_equal(a["fixed"][i,:,0],x[-1])
            np.testing.assert_array_equal(z["fixed_rows"][i],x[2])


def plan(root):
    folder=root/"feedback/coverage"
    folder.mkdir(exist_ok=True)
    out=folder/"study.json"
    body=dict(parent=parent.plan(root),source=sha(__file__),percent=PERCENT,seeds=SEEDS,
              readings=READINGS,cutoffs=MARKERS,trees=grip.TREES,comparisons=COMPARISONS,
              exposure="Compare five probabilities of using the fixed halfway-closure rule for the last "
                       "48 of 64 earlier episodes. All use the same initial 16 and the same random draws. "
                       "Confirm exact reproduction of earlier assignments first.",
              primary="At 5 mm compare the 50 percent mixture to all fixed, then compare with all random. "
                      "Use camera readings and the same number of attempts. Check both source tasks.",
              diagnostic="Evaluate the same accepted rows with exact sensor labels. Repeat the analysis "
                         "at 2.5 and 10 mm. Fit a new predictor for each threshold.",
              scope="The 96 new assignments vary practice only. Reuse the source evaluations for this "
                    "sensitivity analysis. Reserve all 16 additional tasks for a fixed comparison.")
    raw=json.dumps(body,sort_keys=True,indent=2)+"\n"
    if not out.exists():
        out.write_text(raw)
    if out.read_text()!=raw:
        raise ValueError("Protocol differs")
    return sha(out)


def conditions(root,phase):
    b,z=BASE.f.design.training(root,64)
    t=grip.inputs(BASE.f.audit.proposal(b))
    utility=BASE.mm(t.alternative[:,0,grip.RULES.index("gate")])
    verify(root,b,utility)
    all_choices=np.stack([select(b["task"],b["scene"],utility,seed) for seed in SEEDS])
    _,_,d=BASE.f.data(root,phase)
    if phase=="held" and (len(set(d["task"]))!=16 or len(d["scene"])!=384):
        raise ValueError("Incomplete transfer data")
    q=BASE.f.gentle_data.dataset(root,phase,d)
    if set(b["scene"])&set(q["scene"]):
        raise ValueError("Overlapping data")
    test=grip.inputs(BASE.f.audit.proposal(q))
    return b,z,t,all_choices,q,test


def measure(b,z,rows):
    ids,j,y=grip.read(z,rows,np.zeros(len(rows),int))
    exact=b["displacement"][ids[:,None],grip.ACTIONS[j]]
    w=BASE.f.weights(b["task"],b["scene"],ids)
    if len(set(zip(b["task"][ids],b["scene"][ids],strict=True)))!=len(ids):
        raise ValueError("Repeated episode")
    return ids,w,dict(camera=BASE.mm(y[:,1]-y[:,0]),exact=BASE.mm(exact[:,1]-exact[:,0]))


def run(root,phase,limit):
    spec=plan(root)
    print("Coverage",spec,flush=True)
    if phase=="plan":
        return
    b,z,t,choice,q,test=conditions(root,phase)
    y=BASE.mm(BASE.vector(q["displacement"]))>limit
    print("Verified initial assignments",choice.shape,len(q["scene"]),flush=True)
    if phase=="verify":
        return
    estimates={}
    sizes=[]
    summary={}
    for i,seed in enumerate(SEEDS):
        selected=[]
        for share,rows in zip(PERCENT,choice[i],strict=True):
            ids,w,read=measure(b,z,rows)
            row=[len(ids)]
            later=np.isin(ids,rows[INITIAL:])
            for source in READINGS:
                key=source+str(share)
                event=read[source]>limit
                row.append(float(event[later].mean()))
                model=forest(seed,grip.TREES).fit(t.core[ids,0],event.astype(float),sample_weight=w)
                prob=np.where(test.orientation==0.,0.,grip.predict(model,test.core)).clip(0.,1.)
                estimates.setdefault(key,[]).append(prob)
                summary.setdefault(key,[]).append(BASE.event_score(y,prob))
            selected.append(row)
        sizes.append(selected)
        if i%8==7:
            print(phase,limit,i+1,flush=True)
    stats,units=BASE.f.audit.aggregate(q,summary,len(SEEDS),COMPARISONS)
    by_task={}
    for name in np.unique(q["task"]):
        ix=q["task"]==name
        weights=stable_mix(q["task"][ix],q["scene"][ix],int(ix.sum()))
        by_task[str(name)]={}
        for label,p in estimates.items():
            vals=(np.stack(p)[:,ix]-y[ix])**2
            avg=np.einsum("ji,i->j",vals.mean(2),weights)
            by_task[str(name)][label]=avg.tolist()
    for label in estimates:
        avg=np.mean([a[label] for a in by_task.values()])
        np.testing.assert_allclose(avg,stats[label]["brier"]["mean"],atol=1.e-12)
    result=dict(protocol=spec,threshold=limit,seeds=SEEDS,practice=sizes,groups=units.tolist(),
                by_task=by_task,results=stats)
    out=root/"feedback/coverage"/(phase+"-"+str(int(limit*10)))
    out.with_suffix(".json").write_text(json.dumps(result,indent=1,allow_nan=False)+"\n")
    np.savez_compressed(out.with_suffix(".npz"),protocol=spec,seeds=SEEDS,
        rows=choice,threshold=limit,**{k:q[k] for k in ("task","scene","cell","call")},
        **{k:np.stack(v) for k,v in estimates.items()})
    print("Mean camera errors",np.round([stats["camera"+str(p)]["brier"]["mean"] for p in PERCENT],5))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("phase",choices=("plan","verify","pilot","source","held"))
    ap.add_argument("--limit",type=float,choices=MARKERS,default=5.)
    a=ap.parse_args()
    run(a.root,a.phase,a.limit)
