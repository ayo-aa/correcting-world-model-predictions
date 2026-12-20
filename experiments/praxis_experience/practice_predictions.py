"""Predict every training command without using outcomes from its layout.

This extends the one-exposure stereo test with a cross-fitted record of
forecast errors. Four folds hold out all observations from the same scene
index in both tasks. Only one assigned arm and grip result can enter a fit.
The stored predictions support experiments with paired calibrations, the
value of information, and control under uncertain contact.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import json
import numpy as np

import stereo_observations as images
import stereo_update as m
import stereo_score as study
from loop_plan import sha
from response_score import stable_mix
from midpoint_update import SEEDS,TREES

VIEWS = ("current","history","visual","surprise")
FOLDS = 4


def plan(root):
    dest = root/"practice-predictions"
    dest.mkdir(exist_ok=True)
    spec = dict(parent=study.plan(root),code=sha(__file__),views=VIEWS,seeds=SEEDS,trees=TREES,
                training="Every learner receives the original history and one randomly assigned continuation. "
                         "Retain the observations from valid paired views. All commands remain observable.",
                assessment="The paired task layouts with the same scene index always belong to one fold. "
                           "Assign the full set of forecasts before estimating any errors. Check the fit "
                           "without a held group against the independently stored evaluation bank.",
                folds=FOLDS)
    path = dest/"design.json"
    content = json.dumps(spec,sort_keys=True,indent=1)+"\n"
    if not path.exists():
        path.write_text(content)
    if path.read_text()!=content:
        raise ValueError("Changed training assignments")
    return sha(path)


def features(x,q,path):
    n = len(x["hand"])
    # These views only use observed or imagined motion; none requires
    # a model response from the earlier six-step interval.
    blocks,_ = m.earlier(x,np.zeros((n,3,3)))
    test,_ = m.earlier(x,np.ones((n,3,3)))
    for key in VIEWS:
        np.testing.assert_array_equal(blocks[key],test[key])
    geometry = m.geometry(x,q,path)
    return geometry,{k:blocks[k] for k in VIEWS}


def assignment(d,i):
    hold = d["scene"]%FOLDS==i
    if not hold.any() or hold.all() or len(set(d["task"]))!=2:
        raise ValueError("The training fold needs both tasks")
    if set(d["scene"][hold])&set(d["scene"][~hold]):
        raise ValueError("Crossed a layout boundary")
    return hold


def fit(g,z,d,chosen,label,key,seed,keep,trees=TREES):
    rows = np.where(keep)[0]
    act = chosen[rows]
    a = {k:v[rows,act][:,None] for k,v in g.items()}
    w = stable_mix(d["task"][rows],d["scene"][rows],len(rows))
    return m.learn(a,m.base.augment(a,z[key][rows]),label["change"][rows],
                   label["valid"][rows],w,seed,trees)


def bank(g,z,d,chosen,label,key,seed,trees=TREES):
    est = np.full_like(g["displacement"],np.nan,dtype=float)
    for i in range(FOLDS):
        hold = assignment(d,i)
        net = fit(g,z,d,chosen,label,key,seed,~hold,trees)
        h = m.base.rows(g,hold)
        est[hold] = m.predict(net,h,m.base.augment(h,z[key][hold]))
    if not np.isfinite(est).all():
        raise ValueError("Missing predictions")
    return est


def source(root,phase):
    d,x,q,_ = images.data.load(root,phase)
    path = images.requests(root,phase,d,x,q)
    g,view = features(x,q["large"],path["large"])
    return d,x,g,view


def run(root,seeds,quick=False):
    spec = "" if quick else plan(root)
    dest = root/"practice-predictions"
    d,x,g,views = source(root,"train")
    reading,_ = images.outcomes(root,d,x)
    # The reference contains predictions only. Restrict the comparison
    # to a separate read of the 8 development episodes.
    ev,_,e,h = source(root,"pilot")
    p = root/"stereo/pilot-random-0.npz"
    saved = {}
    with np.load(p,allow_pickle=False) as f:
        for k,v in ev.items():
            np.testing.assert_array_equal(f[k],v)
        src = f["large_pred"]
        for name in VIEWS:
            saved[name] = src[:,list(f["methods"]).index(name)]
    for i in seeds:
        path = dest/f"draw-{i}.npz"
        if path.exists() and not quick:
            with np.load(path,allow_pickle=False) as f:
                assert str(f["spec"])==spec and str(f["reference"])==sha(p)
            continue
        seed = SEEDS[i]
        chosen = m.exposure(d,seed,"random")
        label = m.selected(reading,chosen)
        full = {}
        for name in VIEWS:
            fitted = fit(g,views,d,chosen,label,name,seed,np.ones(len(chosen),bool))
            pred = m.predict(fitted,e,m.base.augment(e,h[name]))
            np.testing.assert_array_equal(pred.astype(np.float32),saved[name][i])
            print("Reproduced",i,name,"for",len(pred),"development states",flush=True)
            y = bank(g,views,d,chosen,label,name,seed,5 if quick else TREES)
            full[name] = y.astype(np.float32)
            print("Training forecasts",i,name,y.shape,flush=True)
        if not quick:
            buf = path.with_suffix(".partial")
            with buf.open("xb") as f:
                np.savez_compressed(f,spec=spec,reference=sha(p),choice=chosen,seed=seed,
                                    **full,**d,measured=label["change"],valid=label["valid"])
            buf.replace(path)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--seeds",nargs="+",type=int,choices=tuple(range(len(SEEDS))),default=list(range(len(SEEDS))))
    p.add_argument("--quick",action="store_true")
    a=p.parse_args()
    run(a.root,a.seeds,a.quick)
