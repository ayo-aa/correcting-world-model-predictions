"""Test whether a simple rule for expanding an action set explains a benefit.

Each frozen forecaster supplies all predictions for one fit. Every rule
operates on the same predicted distances. An additional development control
tunes a single margin using privileged replay outcomes on eight episodes.
The comparison on the initial two tasks is exploratory.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from choice_switch import ARMS,verify
from goal_offsets import join,relative,spec
from goal_coordinates import data,average
from image_tracks import project
from midpoint_score import probability
from midpoint_update import length
from reliability_ranking import group_matrix,summarize
from stereo_observations import requests
from loop_plan import sha

DISTANCES = (5,15,30)
EXTRA = (2,8,10,12,18,20,25,40,60)
MARGINS = (0.,.25,.5,1.,2.,3.,5.,8.,12.,20.,1000.)
METHODS = ("history","screen","drop","error","surprise","current")


def design(root):
    cfg = dict(parent=spec(root),code=sha(__file__),radii=DISTANCES,diagnostic=EXTRA,
               margins=MARGINS,methods=METHODS,training="Frozen model. Use the same camera assignment as before.",
               radius="Allow grip changes for requested shifts larger than the 12 mm arm adjustment.",
               threshold="Use a fixed 2 mm predicted advantage or choose a single margin on eight development "
                         "episodes, optimizing mean physical loss for the three original offset sizes. "
                         "The development list includes a 1000 mm conservative control.",
               fixed="Use the arm-only search, all options or the physically closest reachable position.",
               motivation="Exploratory follow-up to the opposing effects of changed grip at 5 and 30 mm. "
                          "Analyze relative targets and current-position targets separately. "
                          "Report the mean at 5, 15 and 30 mm with equal weights.")
    f = root/"stereo"/"margin-plan.json"
    t = json.dumps(cfg,sort_keys=True,indent=1)+"\n"
    if not f.exists():
        f.write_text(t)
    if f.read_text()!=t:
        raise ValueError("Changed decision rule")
    return sha(f)


def action_scores(pred,truth,mask,dist,relative_goal,extra):
    if relative_goal:
        pred,truth = relative(pred),relative(truth)
    axes = np.concatenate([np.eye(3),-np.eye(3)])*dist
    target = axes[None,None,:,None,:]
    cost = length(truth[:,:,None]-target)
    forecast = length(pred[:,:,None]-target)
    p = probability(forecast)
    a = probability(forecast[:,ARMS])
    val = (cost*p).sum(1)
    arm = (cost[:,ARMS]*a).sum(1)
    gain = forecast[:,ARMS].min(1)-forecast.min(1)
    if np.any(gain<0.):
        raise ValueError("All arm options must be available")
    def mean(v):
        return average(v,mask)
    z = dict(arms=mean(arm),full=mean(val),radius=mean(val if dist>12. else arm),
             original=mean(cost[:,0]),best=mean(cost.min(1)))
    for key,t in extra.items():
        choose = gain>t
        z[key] = mean(np.where(choose,val,arm))
        z[key+"_rate"] = mean(choose)
    return z


def basis(root,phase,profile):
    d,x,q,y = data.load(root,phase,profile)
    loc = d["task"] if phase=="held" else d["scene"]
    units,w = group_matrix(d["task"],d["scene"],loc)
    paths = requests(root,phase,d,x,q)
    verify(q,paths)
    truth = join(y["large"]["physical"],y["small"]["physical"],"all")
    path = root/"stereo"/(phase+"-random-"+str(profile)+".npz")
    with np.load(path,allow_pickle=False) as f:
        for k,v in d.items():
            np.testing.assert_array_equal(f[k],v)
        a,b = f["large_pred"],f["small_pred"]
        methods = list(f["methods"])
    def forecasts(name):
        i = methods.index(name)
        return [join(u[i],v[i],"all").astype(float) for u,v in zip(a,b,strict=True)]
    return w,units,truth,y["large"]["mask"],forecasts,sha(path)


def combine(rows):
    return {k:np.mean([r[k] for r in rows],axis=0) for k in rows[0]}


def tune(root):
    w,_,truth,mask,forecasts,ref = basis(root,"pilot",0)
    thresholds = {str(t):t for t in MARGINS}
    settings = {}
    for relative_goal,kind in ((True,"relative"),(False,"absolute")):
        fits = forecasts("history")
        rows = [action_scores(p,truth,mask,d,relative_goal,thresholds) for d in DISTANCES for p in fits]
        avg = combine(rows)
        scores = {k:float(np.sum(w.mean(0)*avg[k])) for k in thresholds}
        settings[kind] = dict(margin=thresholds[min(scores,key=scores.get)],development=scores)
    return settings,ref


def run(root,phase,profile):
    code = design(root)
    if phase=="plan":
        return
    control,pilot = tune(root)
    print("Development",control,flush=True)
    w,units,truth,mask,forecasts,identity = basis(root,phase,profile)
    table = {}
    for method in METHODS:
        f = forecasts(method)
        for relative_goal,kind in ((True,"relative"),(False,"absolute")):
            rows = []
            settings = dict(fixed=2.,tuned=control[kind]["margin"])
            for dist in DISTANCES+(EXTRA if method=="history" else ()):
                a = combine([action_scores(p,truth,mask,dist,relative_goal,settings) for p in f])
                table[method+"_"+kind+"_"+str(dist)] = a
                if dist in DISTANCES:
                    rows.append(a)
            table[method+"_"+kind] = combine(rows)
    for name,r in table.items():
        for k in ("tuned","fixed","radius"):
            for b in ("full","arms","original","best"):
                r[k+"__"+b] = r[k]-r[b]
        r["full__arms"] = r["full"]-r["arms"]
        r["tuned__radius"] = r["tuned"]-r["radius"]
    summary = summarize(table,w,True)
    for key,r in summary.items():
        if key.count("_")==1 or key.startswith("history_relative"):
            print(key,[round(r[n][0],4) for n in ("best","arms","full","radius","fixed","tuned","tuned_rate")],
                  np.round(r["tuned__arms"],4),flush=True)
    f = root/"stereo"/("margin-"+phase+"-"+str(profile)+".json")
    out = dict(protocol=code,fit=identity,pilot=pilot,control=control,units=units.tolist(),results=summary)
    f.write_text(json.dumps(out,indent=1,allow_nan=False)+"\n")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("phase",choices=("plan","eval","held"))
    p.add_argument("--profile",type=int,choices=(0,1),default=0)
    a = p.parse_args()
    run(a.root,a.phase,a.profile)
