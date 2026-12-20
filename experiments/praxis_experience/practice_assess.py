"""Evaluate independent forecasts and paired executions for the decision to seek practice."""
from __future__ import annotations
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np

from collect_response import sha
from joint_response import require
import practice_data as data
import practice_gate as gate
import practice_lock as lock
import practice_roll as sim
import practice_compare as compare
import practice_stats as stats

HERE=Path(__file__).resolve().parent
CODES=(*lock.CODES,"practice_compare.py","practice_stats.py","practice_assess.py","practice_roll.py")


def inputs(root):
    early=lock.decisions(root,root/"selective-choices-v1",sim.FIRST)
    p=sim.estimates(root)
    directory=root/"selective-readout-v1"
    readout=json.loads((directory/"complete.json").read_text())
    require(readout["programs"]==lock.identify(root)["programs"],"Stale model decisions")
    with np.load(directory/"estimates.npz",allow_pickle=False) as f:
        np.testing.assert_array_equal(f["ask"],early["ask"])
        np.testing.assert_array_equal(f["scores"],early["score"])
        np.testing.assert_array_equal(f["potential"][:,1],early["first"])
        flags=f["flags"]
    d=data.design("evaluation")
    g=d["group"]
    goals=d["schedule"][:,3:]
    prev=d["schedule"][:,0]
    ask=early["ask"]
    s=early["score"]
    policy=lock.load(root)
    np.testing.assert_array_equal(ask,s>np.array([policy["thresholds"][k] for k in gate.DECISIONS]))
    for initial in range(24):
        require(len(set(s[prev==initial,1]))==1,"Command-only control used varying information")
    choices=compare.matched(ask,s,g,prev)
    return p,g,goals,prev,choices,flags


def evaluate(z,choices,g,goals,prev,*,loss):
    fixed=stats.Paired(goals,g)
    results={}
    for key,v in z.items():
        results[key]=compare.describe(v,choices,fixed,loss=loss,binary=not loss)
    potential=np.stack([v[:,:,3]-v[:,:,1] for v in z.values()],axis=-1)*(-1. if loss else 1.)
    updated=compare.rate_intervals(g,goals,prev,choices["observed"],potential)
    for name,rows in updated.items():
        for key,r in zip(results,rows,strict=True):
            c=results[key][name]["comparisons"]["observed_vs_layout_random"]
            c["refit_rates"]=r
            print(name,key,"effect",round(c["mean"],6),"CI",np.round(r["ci95"],6),
                  "crossed",np.round(r["crossed_ci95"],6),flush=True)
    return results


def check_outcomes(a):
    require(a.shape==(60,len(sim.FIELDS),len(sim.KEYS)) and np.isfinite(a).all(),
            "Incomplete simulation scores")
    b={k:a[...,i] for i,k in enumerate(sim.KEYS)}
    require(all(np.isin(b[n],[0,1]).all() for n in ("success","confirmed","continuous","late_hit","off_table"))
            and np.all(b["continuous"]<=b["confirmed"]) and np.all(b["confirmed"]<=b["success"])
            and not (b["success"]*b["late_hit"]).any() and ((b["hit"]>=0)==b["success"]).all()
            and np.min(a[...,5:])>=0. and b["command_clipped"].max()<=1.
            and b["peak_edit_mrad"].max()<=120.+1.e-9 and not b["peak_edit_mrad"][:,0].any(),
            "Invalid event or motor command")


def outcomes(root):
    runs=root/"runs"
    reports=[]
    records={}
    for i in range(sim.PARTS):
        folder=runs/f"selective-task-{i}-v1"
        meta=json.loads((folder/"complete.json").read_text())
        rows=meta.pop("rows")
        reports.append(dict(part=i,job=meta.pop("job"),manifest=sha(folder/"complete.json")))
        require(meta==sim.protocol(i)==json.loads((folder/"plan.json").read_text())
                and len(rows)==108//sim.PARTS,"Simulation protocol changed")
        for r in rows:
            f=r["file"]
            require(Path(f).name==f and f not in records and sha(folder/f)==r["sha"]
                    and sha(runs/data.panel.SOURCE/f)==r["source"]
                    and sha(runs/"contact-fresh-a6-v1"/f)==r["panel"],"Changed output or input trajectory")
            records[f]=(i,folder/f,r)
    p,_,_,late=sim.prepare(runs,root)
    d,items=data.plan(runs,"evaluation")
    values=np.full((2160,3,len(sim.FIELDS),len(sim.KEYS)),np.nan)
    seen=np.zeros((2160,3),int)
    for e,ids in items:
        if e["role"]!="fresh":
            continue
        part,path,row=records.pop(e["file"])
        require(row["scene"]==e["scene"] and row["task"]==e["task"] and
                row["executions"]==300 and np.all(d["schedule"][tuple(ids.T)]%sim.PARTS==part),
                "Changed task layout or assignment")
        idx=ids-[0,3]
        i,j=idx.T
        with np.load(path,allow_pickle=False) as f:
            require(str(f["task"])==e["task"] and int(f["scene"])==e["scene"],"Unpaired trial")
            np.testing.assert_array_equal(f["index"],idx)
            params=f["estimates"]
            np.testing.assert_array_equal(params[:,:4],p[i])
            np.testing.assert_allclose(params[:,4],late[i,j],rtol=0,atol=1.e-9)
            a=f["values"]
            check_outcomes(a)
            ordinary=d["group"][i]==4
            require(ordinary.sum()==12,"Missing ordinary-arm checks")
            np.testing.assert_array_equal(a[ordinary,0],np.broadcast_to(f["nominal"],(12,len(sim.KEYS))))
            values[i,j]=a
            seen[i,j]+=1
    require(not records and (seen==1).all() and np.isfinite(values).all(),"Missing or repeated task cells")
    return values,reports


def run(root,out,mode):
    p,g,goals,prev,choices,flags=inputs(root)
    meta=dict(format="practice-analysis-v1",mode=mode,observer=gate.MODELS,fit=lock.MODEL,
              early=sim.FIRST,readout=sim.MAIN,transfer=sim.MEAS,practice_flags=flags.sum(0).tolist(),
              programs={k:sha(HERE/k) for k in CODES})
    if mode=="forecast":
        u,y,f=data.load(root/"runs","evaluation",[3,4,5])
        error=np.stack([gate.forecast_error(p[:,k],u,y) for k in range(4)],axis=-1)
        z=dict(mrad=error)
        meta["target_flags"]=f.sum(0).tolist()
    elif mode=="task":
        prior=root/"selective-forecast-v1.json"
        base=json.loads(prior.read_text())
        require(base["readout"]==sim.MAIN and base["mode"]=="forecast" and base["early"]==sim.FIRST,
                "Missing primary forecasts")
        raw,reports=outcomes(root)
        meta.update(archives=reports,forecasts=sha(prior),executions=int(np.prod(raw.shape[:-1])),
                    failure="The simulator failure flag includes distractor events in color tasks.")
        z={k:raw[...,sim.KEYS.index(k)] for k in ("success","confirmed","continuous","off_table")}
        # A lower failure rate is desirable. This field records the absence of failure.
        z["avoided_failure"]=1.-z.pop("off_table")
    else:
        raise ValueError("Unsupported analysis")
    results=evaluate(z,choices,g,goals,prev,loss=mode=="forecast")
    with out.open("x") as f:
        json.dump(dict(**meta,effects=results),f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("mode",choices=("forecast","task"))
    run(**vars(p.parse_args()))
