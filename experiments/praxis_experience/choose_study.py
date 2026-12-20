"""Does choosing a more revealing prior position improve later predictions?"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

import choose_practice as policy
import grip_pairs_study as base
import grip_pairs as g
import grip_ranking
from partial_execution import sha

SEEDS=base.SEEDS
PAIRS=tuple(("transfer",v) for v in policy.MODES if v!="transfer")+(("likely","random"),
        ("fixed","random"),("mixed","random"),("mixed","fixed"),("video","random"))
LEVELS={"low":0,"full":2}


def plan(root):
    p=root/"feedback/choose"
    p.mkdir(exist_ok=True,parents=True)
    path=p/"design.json"
    codes=("choose_practice.py","choose_study.py","grip_pairs.py")
    settings=dict(parent=grip_ranking.plan(root),code={k:sha(Path(__file__).with_name(k)) for k in codes},
        seeds=SEEDS,draws=base.f.audit.DRAWS,selectors=policy.MODES,levels=LEVELS,
        schedule=[policy.INITIAL,policy.BLOCK],trees=policy.TREES,noise=policy.NOISE,tests=PAIRS,
        support="One stored position from each of 64 prior episodes. Execute two grip commands there "
                "with an identical arm path. The remaining observations in the same simulation are "
                "hidden. Use the same 16 initial random positions per order. Observe motion using "
                "the measured camera positions. No replacement if either track fails.",
        acquisition="Compare random choice, a fixed halfway-closure rule, predicted separation over "
                    "5 mm, variation across tree predictions and expected reduction in that variation "
                    "at other opportunities. For the latter compare adding video or permuting the "
                    "observed prior labels. A mixed policy reserves half of later states at random.",
        evaluation="Fit the same geometric predictors with the resulting exposures for every method. "
                   "Predict on all eligible situations, including quiet ones. Keep measurements of large "
                   "effects during acquisition separate from scored events in the new movements.",
        primary="Train with small pairs and test at a different small amplitude. Compare transfer with "
                "random choice and the fixed rule by squared probability error on the 5 mm event.",
        secondary="Score 3D contrast error and directional choice. Repeat for full opening versus "
                  "closing. Source and pilot development inform the method. The 16 separate tasks "
                  "supply the prospective evaluation.")
    txt=json.dumps(settings,sort_keys=True,indent=2)+"\n"
    if not path.exists():
        path.write_text(txt)
    if path.read_text()!=txt:
        raise ValueError("Changed acquisition design")
    return sha(path)


def acquire(root,level,train,cam,table,spec):
    out=root/"feedback/choose"/level
    out.mkdir(exist_ok=True,parents=True)
    path=out/"exposure.npz"
    kind=LEVELS[level]
    if not path.exists():
        history={k:[] for k in policy.MODES}
        reports={k:[] for k in policy.MODES}
        for seed in SEEDS:
            common=None
            for label in policy.MODES:
                requested=[]
                def reader(r,k):
                    if k!=kind or np.isin(r,requested).any():
                        raise ValueError("Second reading or changed experiment")
                    requested.extend(list(r))
                    a,b,y=g.read(cam,r,np.full(len(r),k))
                    return a,y
                actions,seen,y=policy.collect(table,train["task"],train["scene"],label,seed,reader,kind)
                np.testing.assert_array_equal(requested,actions[:,0])
                if len(set(zip(train["task"][requested],train["scene"][requested],strict=True)))!=64:
                    raise ValueError("Require one experiment per episode")
                current=actions[:policy.INITIAL]
                if common is None:
                    common=current
                np.testing.assert_array_equal(common,current)
                history[label].append(actions)
                active=base.mm(y[:,1]-y[:,0])>g.LIMIT
                later=~np.isin(seen,current[:,0])
                reports[label].append([len(seen),int(active.sum()),int(later.sum()),int(active[later].sum())])
            print(level,"practice",seed,flush=True)
        with path.open("xb") as f:
            np.savez_compressed(f,design=spec,seeds=SEEDS,kind=kind,
                **{n:np.stack(s) for n,s in history.items()},
                **{"counts_"+n:np.array(r) for n,r in reports.items()},
                **{k:train[k] for k in ("task","scene","call")})
    with np.load(path,allow_pickle=False) as z:
        if str(z["design"])!=spec or int(z["kind"])!=kind:
            raise ValueError("Inconsistent acquisition policy")
        np.testing.assert_array_equal(z["seeds"],SEEDS)
        for k in ("task","scene","call"):
            np.testing.assert_array_equal(z[k],train[k])
        assignments={k:z[k] for k in policy.MODES}
        counts={k:z["counts_"+k].tolist() for k in policy.MODES}
    return assignments,counts,sha(path)


def calculate(train,camera,table,test,assignments,kind):
    menu=g.inputs(base.f.audit.proposal(test))
    result={k:[] for k in policy.MODES}
    for k in policy.MODES:
        for seed,listing in zip(SEEDS,assignments[k],strict=True):
            active=listing[:,0]
            rows,j,y=g.read(camera,active,np.full(len(active),kind))
            np.testing.assert_array_equal(listing[:,1],np.isin(active,rows))
            w=base.f.weights(train["task"],train["scene"],rows)
            values=g.fit(table,rows,j,y,w,{"q":menu},seed)["q"]
            result[k].append(values)
    return result


def run(root,phase,level):
    spec=plan(root)
    print("Choose positions",spec,flush=True)
    if phase=="plan":
        return
    b,z=base.f.design.training(root,64)
    features=g.inputs(base.f.audit.proposal(b))
    choices,counts,digest=acquire(root,level,b,z,features,spec)
    if phase=="assign":
        return
    _,_,q=base.f.data(root,phase)
    if phase=="held" and (len(q["scene"])!=384 or len(set(q["task"]))!=16):
        raise ValueError("Require complete transfer")
    if set(b["scene"])&set(q["scene"]) or set(b["split"])!={"train"}:
        raise ValueError("Source and target must be separate")
    if level=="low":
        q=base.f.gentle_data.dataset(root,phase,q)
    table=calculate(b,z,features,q,choices,LEVELS[level])
    truth=base.vector(q["displacement"])
    size=base.mm(truth)
    event=size>g.LIMIT
    scores={}
    for label,estimates in table.items():
        scores[label]=[]
        for data in estimates:
            p=data["probability"]
            row=base.event_score(event,p)
            v=grip_ranking.compare(q,p,size)
            row.update({k:v[k] for k in ("start","direction","gain_start","gain_direction")})
            for key in ("direct","mixture","medoid","selective"):
                d=base.estimate_score(truth,data[key])
                row.update({key+"_"+f:d[f] for f in ("error","progress","squared")})
            scores[label].append(row)
    stats,groups=base.f.audit.aggregate(q,scores,len(SEEDS),PAIRS)
    dest=root/"feedback/choose"/level
    report=dict(protocol=spec,exposure=digest,assignments=counts,groups=groups.tolist(),scores=stats)
    (dest/(phase+".json")).write_text(json.dumps(report,indent=1,allow_nan=False)+"\n")
    np.savez_compressed(dest/(phase+".npz"),protocol=spec,seeds=SEEDS,exposure=digest,
        **{k:q[k] for k in ("task","scene","call","cell")},
        **{n:np.stack([t["probability"] for t in arr]) for n,arr in table.items()})
    print(phase,level,{k:round(stats[k]["brier"]["mean"],4) for k in policy.MODES},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("phase",choices=("plan","assign","pilot","source","held"))
    parser.add_argument("--level",choices=tuple(LEVELS),default="low")
    args=parser.parse_args()
    run(args.root,args.phase,args.level)
