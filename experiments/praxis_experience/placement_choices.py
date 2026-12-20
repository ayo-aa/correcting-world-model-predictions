"""Score the selected short paths before the first goal in each physical episode."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import json
import argparse

import numpy as np

from placement_goal import Goal
from placement_results import PANELS
from response_design import GROUP,HORIZON as H


def windows(file):
    with np.load(file,allow_pickle=False) as z:
        m=json.loads(str(z["metadata"]))
        goal=Goal(**m["goal"])
        n=m["summary"]["ticks"]
        hit=m["summary"]["success_tick"]
        trace=z["trace"]
        estimate=z["estimates"]
        votes=z["activity"]
        xyz=z["position"]
        touch=z["touch"]
        ok=z["conditions"]
        changes=z["changes"]
        assert len(trace)==len(estimate)==len(votes)
    rows=[]
    for i,(t,k) in enumerate(trace):
        if hit is not None and t>=hit:
            break
        assert t+H<=n or hit is None
        if t+H>n:
            continue
        assert 0<=k<=3 and k==np.argmax(votes[i])
        passed=bool(votes[i,k])
        stop=t+H+1
        measured=bool(ok[stop-goal.hold:stop].all())
        pos=xyz[t+1:stop]
        active=touch[t+1:stop]>0
        actual=bool(goal.evaluate(pos,active))
        realized=bool(changes[t:t+H].any())
        local=bool(hit is not None and t<hit<=t+H)
        err=estimate[i,k,:,:len(goal.half),:3]-pos
        rows.append(dict(method=m["method"],task=m["task"],scene=m["scene"],world=m["world"],step=int(t),
                         selection=int(k),pass_forecast=passed,observed=measured,geometric=actual,hit=local,
                         changed=realized,error_mm=float(1000*np.linalg.norm(err,axis=-1).mean()),
                         identified=bool(votes[i].any()),lagged=bool(t%24!=21)))
    return rows


def describe(records):
    def n(key):
        return sum(x[key] for x in records)
    changed=[r for r in records if r["changed"]]
    return dict(windows=len(records),pass_forecast=n("pass_forecast"),observed=n("observed"),
                correct_positive=sum(r["pass_forecast"] and r["observed"] for r in records),
                false_negative=sum(not r["pass_forecast"] and r["observed"] for r in records),
                goal_mismatch=sum(r["geometric"]!=r["observed"] for r in records),
                local_hits=n("hit"),changes=len(changed),change_hits=sum(r["hit"] for r in changed),
                change_held=sum(r["observed"] for r in changed),
                changes_by_group=dict(Counter(GROUP[r["task"]] for r in changed)),
                action_counts=dict(Counter(x["selection"] for x in records)))


def run(folder,analysis,dest):
    study=json.loads((analysis/"summary.json").read_text())
    paths=[]
    for case in study["data"]:
        for name in ("feedback","wrong","off","empty","timing"):
            f=folder/f"{case['scene']}-{case['task']}-w{case['world']}-{name}.npz"
            paths.extend(windows(f))
    report={}
    for k,worlds in PANELS.items():
        if k not in study["panels"]:
            continue
        report[k]={}
        for name in ("feedback","wrong","off","empty","timing"):
            group=[x for x in paths if x["method"]==name and x["world"] in worlds]
            report[k][name]=describe(group)
        print(k,report[k]["feedback"])
    dest.mkdir(exist_ok=False)
    (dest/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    (dest/"windows.json").write_text(json.dumps(paths,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("folder","analysis","dest"):
        p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
