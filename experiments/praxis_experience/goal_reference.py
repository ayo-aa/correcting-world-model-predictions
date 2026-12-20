"""Cross the source of a goal with knowledge of the original action's endpoint.

Both planners see the same physical target for each pair. The calibrated
one receives the original endpoint from replay. Equivalently it receives
the requested displacement relative to that endpoint. This is a diagnostic
control. It provides privileged information for an absolute request.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from choice_switch import ARMS,REPLACE
from goal_coordinates import average
from margin_choice import basis,DISTANCES,design
from midpoint_score import probability
from midpoint_update import length
from reliability_ranking import summarize
from loop_plan import sha


def compute(pred,truth,target,mask):
    mm = length(truth[:,:,None]-target[:,None])
    distances = length(pred[:,:,None]-target[:,None])
    restricted = probability(distances[:,ARMS])
    full = probability(distances)
    local = (full*mm).sum(1)
    swapped = (full*mm[:,REPLACE]).sum(1)
    arm = (restricted*mm[:,ARMS]).sum(1)
    improve = local-arm
    def mean(v):
        return average(v,mask)
    exact = mm.min(1)
    def subgroup(condition):
        return mean(improve*condition),mean(np.broadcast_to(condition,improve.shape))
    moving,prevalence = subgroup(length(truth[:,:1])>5.)
    close,other = subgroup(length(truth[:,:1])<=5.)
    np.testing.assert_allclose(moving+close,mean(improve),atol=1.e-9)
    np.testing.assert_allclose(other+prevalence,1.)
    return dict(arms=mean(arm),full=mean(local),change=mean(improve),
                arm_effect=mean(swapped-arm),grip_effect=mean(local-swapped),
                start=mean(mm[:,0]),best=mean(exact),prevalence=prevalence,
                moving_contribution=moving,other_contribution=close)


def run(root,phase,profile):
    w,units,truth,mask,forecasts,origin = basis(root,phase,profile)
    path = root/"stereo"/("margin-"+phase+"-"+str(profile)+".json")
    previous = json.loads(path.read_text())
    assert previous["protocol"]==design(root)
    table = {}
    for name in ("history","current","drop"):
        values = forecasts(name)
        for dist in DISTANCES:
            delta = np.concatenate([np.eye(3),-np.eye(3)])[None,:,None,:]*dist
            for goal in ("relative","absolute"):
                target = delta+(truth[:,:1] if goal=="relative" else 0.)
                key = name+"_"+goal+"_"+str(dist)
                for calibration in (False,True):
                    rows = []
                    for pred in values:
                        estimate = pred-pred[:,:1]+truth[:,:1] if calibration else pred
                        rows.append(compute(estimate,truth,target,mask))
                    table[key+("_known" if calibration else "_estimated")] = {
                        k:np.mean([r[k] for r in rows],0) for k in rows[0]}
                table[key+"_calibration"] = {k:table[key+"_known"][k]-table[key+"_estimated"][k]
                                             for k in rows[0]}
            for label in ("estimated","known"):
                at = "_"+str(dist)+"_"+label
                a,b = [table[name+"_"+goal+at] for goal in ("relative","absolute")]
                table[name+"_goal"+at] = {k:b[k]-a[k] for k in a}
    results = summarize(table,w,True)
    for name,r in results.items():
        if "goal" in name or "calibration" in name:
            continue
        k,kind = name.rsplit("_",1)
        if ("relative" in name)==(kind=="known"):
            np.testing.assert_allclose(previous["results"][k]["full__arms"],r["change"],atol=1.e-9)
        if name.startswith("history"):
            print(name,[round(r[m][0],4) for m in ("arms","full","change","arm_effect","grip_effect",
                                                   "moving_contribution","other_contribution")],flush=True)
    doc = dict(parent=sha(path),input=origin,phase=phase,profile=profile,code=sha(__file__),
               units=units.tolist(),results=results)
    out = root/"stereo"/("reference-"+phase+"-"+str(profile)+".json")
    out.write_text(json.dumps(doc,allow_nan=False,indent=1)+"\n")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("phase",choices=("eval","held"))
    p.add_argument("--profile",type=int,choices=(0,1),default=0)
    a=p.parse_args()
    run(a.root,a.phase,a.profile)
