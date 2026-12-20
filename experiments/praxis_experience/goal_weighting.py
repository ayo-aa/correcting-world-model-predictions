"""Audit sensitivity to repeated goals in the two action menus.

The main analysis samples an intervention. This sensitivity analysis
samples an occupied displacement bin, then a uniformly chosen member.
It preserves each state, task and named object's total weight. No choice
rule receives an outcome, a target identity or a weight.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import goal_coordinates as coord
from midpoint_score import physical_cost, reduce_body, select
from reliability_ranking import group_matrix, summarize
from loop_plan import sha

RESOLUTION = (0.,1.e-6,.1,1.)
LEARNERS = ("current","local","observed","visual","surprise","gate")


def weights(x,resolution):
    if x.ndim!=4 or x.shape[-2:]!=(3,3) or not np.isfinite(x).all() or resolution<0.:
        raise ValueError("Use a finite displacement for each goal and color")
    if resolution==0.:
        return np.full(x.shape[:-1],1./x.shape[1])
    key = np.rint(x/resolution)
    count = (key[:,:,None]==key[:,None]).all(-1).sum(2)
    raw = 1./count
    return raw/raw.sum(1,keepdims=True)


def losses(actual,other,models):
    mm,px,desc = physical_cost(actual,other)
    p = select(actual["truth"],desc)
    mask = actual["mask"]
    def after(q,cost):
        return (q*cost).sum(1)
    basic = dict(praxis=mm[:,0],optimal=mm.min(1),perfect_image=after(p,mm),
                 change=after(p,mm)-mm[:,0],harm5=after(p,mm>mm[:,:1]+5.),
                 potential5=(mm[:,0]-mm.min(1))>=5.,original_px=px[:,0],image_px=after(p,px))
    for name,bank in models.items():
        basic[name] = np.mean([after(select(a.astype(float),desc),mm) for a in bank],0)
        basic[name+"_change"] = basic[name]-basic["praxis"]
    out = {}
    for resolution in RESOLUTION:
        w = weights(other["physical"][:,1:],resolution)
        out[str(resolution)] = {name:reduce_body((values*w).sum(1),mask)
                                for name,values in basic.items()}
    return out


def run(root,phase,part):
    d,x,q,y = coord.data.load(root,phase)
    units,w = group_matrix(d["task"],d["scene"],d["task"] if phase=="held" else d["scene"])
    tag = phase if phase!="source" else phase+"-"+str(len(d["task"])//4)
    folder = root/"midpoint-results"
    meta = dict(parent=coord.design(root),code=sha(__file__),phase=phase,units=units.tolist())
    for k,other in (("large","small"),("small","large")):
        models = {}
        if not part:
            path = folder/(tag+"-random-0.npz")
            with np.load(path,allow_pickle=False) as f:
                for key,val in d.items():
                    np.testing.assert_array_equal(f[key],val)
                bank = f[k+"pred"]
                models = {a:bank[:,list(f["methods"]).index(a)] for a in LEARNERS}
                meta["predictions"] = sha(path)
        z = losses(y[k],y[other],models)
        scores = summarize(z,w,phase in ("eval","held"))
        meta[k] = scores
        for r,row in scores.items():
            print(k,r,np.round(row["change"],4),*[round(row[n][0],4)
                  for n in ("praxis","perfect_image","optimal","harm5","potential5",*models)],flush=True)
        # Compare both source tasks separately. The test on new tasks uses a single aggregate.
        if phase!="held":
            split = {}
            for name in np.unique(d["task"]):
                use = d["task"]==name
                _,a = group_matrix(d["task"][use],d["scene"][use],d["scene"][use])
                split[name] = summarize({r:{s:t[use] for s,t in row.items()} for r,row in z.items()},
                                        a,phase=="eval")
            meta[k+"_by_task"] = split
    if not part:
        path = folder/("weighting-"+tag+".json")
        path.write_text(json.dumps(meta,allow_nan=False,indent=1)+"\n")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("phase",choices=("pilot","source","eval","held"))
    p.add_argument("--oracle-only",action="store_true")
    a = p.parse_args()
    run(a.root,a.phase,a.oracle_only)
