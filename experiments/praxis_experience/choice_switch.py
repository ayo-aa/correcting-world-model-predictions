"""Decompose the result of enlarging an action menu using actual replays.

Start with the planner restricted to the 13 arm choices. Replace its arm
with the one chosen in the 47-option search while keeping original finger
commands. Then replace the fingers with those from the 47-option search.
This fixed order measures the grip effect conditional on the new arm.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

import goal_coordinates as goals
import goal_offsets as offsets
from goal_offsets import join,relative
from midpoint_score import probability
from midpoint_update import length
from reliability_ranking import group_matrix,summarize
from loop_plan import sha
from stereo_observations import requests

METHODS = ("current","history","screen","drop","error","surprise")
ARMS = np.r_[0:7,25:31]
REPLACE = np.r_[0,np.tile(np.arange(1,7),4),np.tile(np.arange(25,31),3),[0,0,0,0]]
GROUPS = {"floor":range(7,13),"open":range(13,19),"closed":range(19,25),
          "small":range(31,45),"time":range(45,47)}


def verify(q,path):
    xyz = join(path["large"].reshape(-1,25,6,3),path["small"].reshape(-1,23,6,3),"all")
    g = np.concatenate((q["large"]["grip"],q["small"]["grip"][:,1:]),1)
    np.testing.assert_array_equal(xyz,xyz[:,REPLACE])
    np.testing.assert_array_equal(g[:,ARMS],np.broadcast_to(g[:,:1],g[:,ARMS].shape))
    mask = (g!=g[:,:1]).any(2)
    assert mask.shape==xyz.shape[:2]
    return mask


def explain(pred,truth,target,mask,changed):
    if pred.shape!=truth.shape or pred.shape[1:]!=(47,3,3):
        raise ValueError("Expect both menus with a single original command")
    cost = length(truth[:,:,None]-target[:,None])
    expected = length(pred[:,:,None]-target[:,None])
    chosen = probability(expected)
    restricted = probability(expected[:,ARMS])
    mixed = cost[:,REPLACE]
    def reduce(z):
        return goals.average(z,mask)
    def score(a,rule=chosen):
        return reduce((rule*a).sum(1))
    base = score(cost[:,ARMS],restricted)
    alt = score(mixed)
    final = score(cost)
    switch = cost-mixed
    novel = changed[:,:,None,None]
    res = dict(restricted=base,swap_arm=alt,full=final,total=final-base,arm=alt-base,
               fingers=final-alt,changed=score(novel),lost=score(switch>1.e-7),
               won=score(switch<-1.e-7),bad=score(switch>5.),good=score(switch<-5.),
               positive=score(np.maximum(switch,0.)),negative=score(np.minimum(switch,0.)),
               expected=score(expected)-score(expected[:,ARMS],restricted),
               expected_switch=score(expected-expected[:,REPLACE]))
    np.testing.assert_allclose(res["arm"]+res["fingers"],res["total"],atol=1.e-9)
    np.testing.assert_allclose(res["fingers"],res["positive"]+res["negative"],atol=1.e-9)
    for name,index in GROUPS.items():
        selected = np.zeros(47,bool)
        selected[list(index)] = True
        flags = selected[None,:,None,None]
        res[name+"_loss"] = score(switch*flags)
        res[name+"_rate"] = score(novel&flags)
    np.testing.assert_allclose(sum(res[n+"_loss"] for n in GROUPS),res["fingers"],atol=1.e-9)
    return res


def main(root,phase,profile):
    d,x,q,y = goals.data.load(root,phase,profile)
    wtag = d["task"] if phase=="held" else d["scene"]
    unit,w = group_matrix(d["task"],d["scene"],wtag)
    inputs = root/"stereo"/(phase+"-random-"+str(profile)+".npz")
    goals_3d = goals.goals(y["large"]["physical"])
    path = requests(root,phase,d,x,q)
    changed = verify(q,path)
    truth = join(y["large"]["physical"],y["small"]["physical"],"all")
    mask = y["large"]["mask"]
    reports = {}
    with np.load(inputs,allow_pickle=False) as f:
        for k,v in d.items():
            np.testing.assert_array_equal(f[k],v)
        bank = [f[k+"_pred"] for k in ("large","small")]
        for name in METHODS:
            i = list(f["methods"]).index(name)
            forecasts = [join(a[i],b[i],"all").astype(float) for a,b in zip(*bank,strict=True)]
            for key in offsets.OFFSET:
                vals = [explain(relative(z),relative(truth),goals_3d[key],mask,changed) for z in forecasts]
                item = {k:np.mean([v[k] for v in vals],0) for k in vals[0]}
                reports[name+"_"+key] = item
    summary = summarize(reports,w,True)
    check = root/"stereo"/("offsets-"+phase+"-random-"+str(profile)+".json")
    pair = json.loads(check.read_text())["results"]
    for name in METHODS:
        for key in offsets.OFFSET:
            r = summary[name+"_"+key]
            np.testing.assert_allclose(pair["all__arms_"+key]["two-"+name],r["total"],atol=1.e-8)
            print(name,key,[round(r[k][0],4) for k in ("restricted","swap_arm","full","arm","fingers",
                  "changed","lost","won","bad","good","expected","expected_switch")],flush=True)
    out = dict(code=sha(__file__),parent=sha(check),profile=profile,phase=phase,
               units=unit.tolist(),summary=summary)
    if phase=="eval":
        out["task"] = {}
        for task in np.unique(d["task"]):
            use = d["task"]==task
            _,mw = group_matrix(d["task"][use],d["scene"][use],d["scene"][use])
            out["task"][task] = summarize({k:{j:b[use] for j,b in row.items()}
                                           for k,row in reports.items()},mw,False)
    file = root/"stereo"/("switch-"+phase+"-"+str(profile)+".json")
    file.write_text(json.dumps(out,indent=1,allow_nan=False)+"\n")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("phase",choices=("eval","held"))
    p.add_argument("--profile",type=int,choices=(0,1),default=0)
    a = p.parse_args()
    main(a.root,a.phase,a.profile)
