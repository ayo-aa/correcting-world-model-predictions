"""Separate choice of targets from choice of available commands.

Every state receives six signed displacements along simulator axes for
each distance. A second diagnostic moves the reference to the unmodified
endpoint. Both menus face the same targets. Neither study supplies a
physical endpoint measurement to train or refine the action predictor.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import goal_coordinates as goals
from midpoint_update import length
from midpoint_score import select
from image_tracks import project
from reliability_ranking import group_matrix,summarize
from loop_plan import sha


def study(initial,actions,targets):
    xyz = actions["physical"]
    diff = length(xyz[:,:,None]-targets[:,None])
    requested = project(initial[:,None]+.001*targets)-project(initial[:,None])
    choice = select(actions["truth"],requested)
    start = diff[:,0]
    true = diff.min(1)
    best = (choice*diff).sum(1)
    def reduce(v):
        return goals.average(v,actions["mask"])
    return dict(original=reduce(start),pixel=reduce(best),physical=reduce(true),
                cost=reduce(best-start),lost=reduce(best-true),opportunity=reduce(start-true),
                harmful=reduce((choice*(diff>start[:,None]+5.)).sum(1)))


def main(root,phase):
    d,x,q,y = goals.data.load(root,phase)
    initial = goals.auxiliary(root,phase,d,x,q)[2]
    original = y["large"]["physical"][:,:1]
    np.testing.assert_array_equal(original,y["small"]["physical"][:,:1])
    key,w = group_matrix(d["task"],d["scene"],d["task"] if phase=="held" else d["scene"])
    out = {}
    for name,distance in goals.goals(y["large"]["physical"]).items():
        if name=="teacher":
            continue
        for origin,point in (("current",0.),("endpoint",original)):
            u,v = [study(initial,y[k],distance+point) for k in ("large","small")]
            np.testing.assert_allclose(u["original"],v["original"])
            out[origin+"_"+name+"_large"] = u
            out[origin+"_"+name+"_small"] = v
            out[origin+"_"+name+"_difference"] = {k:u[k]-v[k] for k in u}
    z = summarize(out,w,phase in ("eval","held"))
    for k,v in z.items():
        if "difference" in k:
            continue
        print(k,[round(v[m][0],4) for m in ("original","pixel","physical","harmful")],np.round(v["cost"],4))
    obj = dict(protocol=goals.design(root),code=sha(__file__),phase=phase,units=key.tolist(),result=z)
    p = root/"midpoint-results"/("common-"+phase+".json")
    p.write_text(json.dumps(obj,indent=1,allow_nan=False)+"\n")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("phase",choices=("pilot","eval","held"))
    a = p.parse_args()
    main(a.root,a.phase)
