"""Summarize paired task corrections under return, novelty and restricted memories."""
from pathlib import Path
import argparse
import json
import numpy as np
from recall_rollout import METHODS,KEYS,CODES,HERE,sha
from joint_response import require
from joint_recall import labels,metrics

LOCK="24be83195dd24ed0419bc514f6fb9dd4be07c055b4309a6351b280e271df22c9"


def load(base):
    earlier=base/"recall-assigned-v1"
    stream=base/"runs/joint-stream-test-v1"
    folder=base/"runs/recall-roll-v1"
    previous=json.loads((earlier/"complete.json").read_text())
    report=json.loads((folder/"complete.json").read_text())
    require(sha(earlier/"complete.json")==report["reference"]==LOCK and
            sha(earlier/"predictions.npz")==previous["predictions"] and
            sha(stream/"complete.json")==previous["measurements"],"Changed sensors or predictions")
    require(report["programs"]=={k:sha(HERE/k) for k in CODES} and report["format"]=="recall-rollout-v1" and
            len(report["rows"])==54 and report["cells"]==1296*2*len(METHODS),"Wrong run or incomplete assignment")
    with np.load(earlier/"predictions.npz") as z:
        target=z["targets"].ravel()
        predictions=np.stack([z[k] for k in METHODS],1).reshape(1296,2,len(METHODS),2,7)
    values=np.full((1296,2,len(METHODS),len(KEYS)),np.nan)
    cover=np.zeros(1296)
    tasks=np.empty(1296,dtype="<U40")
    totals=0
    seen=set()
    for row in report["rows"]:
        f=folder/row["file"]
        require(f.parent==folder and sha(f)==row["sha"] and sha(stream/f.name)==row["source"]
                and row["n"]==24 and row["scene"] not in seen,"Missing, modified or duplicate scene")
        seen.add(row["scene"])
        with np.load(f) as z:
            i=z["indices"]
            require(len(i)==len(set(i))==24 and np.all((i>=0)&(i<1296)) and
                    int(z["scene"])==row["scene"] and (target[i]==row["scene"]).all() and
                    tuple(z["methods"])==METHODS and tuple(z["fields"])==KEYS,"Changed assignments")
            cover[i]+=1
            tasks[i]=str(z["task"])
            values[i]=z["values"]
            require(z["nominal"][5]==z["nominal"][6]==0,"The original replay differs")
            total=0
            for j in i:
                cache={}
                for b in range(2):
                    for a,k in enumerate(METHODS):
                        key=(k in ("original","local12","mix12"),tuple(predictions[j,b,a].ravel()))
                        if key in cache:
                            np.testing.assert_array_equal(values[j,b,a],cache[key])
                        cache[key]=values[j,b,a]
                total+=len(cache)
            require(total==int(z["trials"])==row["trials"],"Wrong number of unique executions")
            totals+=total
    require(totals==report["branches"] and (cover==1).all() and np.isfinite(values).all(),"Incomplete coverage")
    require(np.isin(values[...,:4],[0,1]).all() and (values[...,2]<=values[...,1]).all()
            and (values[...,1]<=values[...,0]).all(),"Invalid outcome")
    for k in ("original","local","local12","mix12"):
        np.testing.assert_array_equal(values[:,0,METHODS.index(k)],values[:,1,METHODS.index(k)])
    return values.reshape(2592,len(METHODS),len(KEYS)),tasks,totals


def paired(first,second):
    d=first-second
    statistic=metrics(d.mean(),d)
    if np.isin(d,[-1.,0.,1.]).all():
        statistic.update(rescues=int((d>0).sum()),harms=int((d<0).sum()),
                         delta_pp=float(100*d.mean()),ci95_pp=(100*np.asarray(statistic["interval"])).tolist())
    return statistic


def analyze(values,tasks):
    matched,slot=labels(len(values))
    report={}
    for field in ("success","confirmed","continuous","pinch_mm","object_mm","off_table"):
        j=KEYS.index(field)
        c=METHODS.index("recall")
        res={}
        for name,mask in (("return",matched),("novel",~matched)):
            a=values[mask,:,j]
            details={method:dict(mean=float(a[:,i].mean()),total=float(a[:,i].sum()),
                         recall_minus=paired(a[:,c],a[:,i])) for i,method in enumerate(METHODS)}
            if field=="success":
                details["by_task"]={str(t):dict(zip(METHODS,a[tasks==t].sum(0).astype(int).tolist(),strict=True))
                                    for t in np.unique(tasks)}
                details["by_lag"]={str(lag):dict(zip(METHODS,a[7-slot[mask]==lag].sum(0).astype(int).tolist(),strict=True))
                                   for lag in range(8)}
            res[name]=details
        res["return_minus_novel"]=paired(values[matched,c,j],values[~matched,c,j])
        equal=values[matched,c,j]*.5+values[~matched,c,j]*.5
        res["balanced_minus_local"]=paired(equal,values[matched,METHODS.index("local"),j])
        report[field]=res
    return report


def run(base,out):
    results,tasks,n=load(base)
    scores=analyze(results,tasks)
    data=dict(scores=scores,unique_branches=n,scenes=54,blocks=27,per_case=1296,lock=LOCK,
              code=sha(Path(__file__)),simulation=sha(base/"runs/recall-roll-v1/complete.json"))
    with out.open("x") as h:
        json.dump(data,h,indent=2,allow_nan=False)
    for field in ("success","confirmed","continuous"):
        print(field)
        for group in ("return","novel"):
            t=scores[field][group]
            print(group,{k:int(t[k]["total"]) for k in METHODS})
            print("vs local",t["local"]["recall_minus"])
        print("return minus novel",scores[field]["return_minus_novel"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("out",type=Path)
    run(**vars(p.parse_args()))
