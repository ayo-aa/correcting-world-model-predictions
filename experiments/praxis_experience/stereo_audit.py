"""Audit visibility, endpoint position and motion measurement on training episodes.

The post-execution simulator coordinates are restricted to this audit.
The separate model fitter consumes color tracks and measured hand poses.
This audit preserves missing values in denominators used for coverage.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from loop_plan import ORIGINS,sha
from midpoint_update import length,dot
from reliability_contrast import bodies
from stereo_observations import data,read
from goal_coordinates import normal,EYE


def quality(root,file,spec,profile):
    a = read(root,file,profile,spec)
    with np.load(root/"continuation-archive"/file,allow_pickle=False) as b:
        assert b["verified"] and 2100<=int(b["scene"])<=2131
        id = bodies(b["objects"])
        visible = id>=0
        xyz = b["positions"][:,:,[0,6]][:,:,:,np.maximum(id,0)][:,:,:,visible]
    y = (xyz[:,:,1]-xyz[:,:,0])*1000.
    first = xyz[:,0,0]
    obs = a["change"][:,:,visible]
    ok = a["valid"][:,:,visible]
    valid = a["first"][:,visible]
    measured = a["initial"][:,visible]
    position_error = (measured-first)*1000.
    error = obs-y
    direction = normal(first-EYE)
    along = dot(error,direction[:,None])
    normal_error = error-along[...,None]*direction[:,None]
    np.testing.assert_allclose(length(error)**2,length(normal_error)**2+along**2,atol=1.e-7)
    return dict(available=ok,first=valid,initial_mm=length(position_error),change_mm=length(error),
                view_mm=abs(along),plane_mm=length(normal_error),truth_mm=length(y),
                delta_mm=length((error[:,1:]-error[:,:1])),delta_ok=ok[:,1:]&ok[:,:1],
                response_mm=length(y[:,1:]-y[:,:1]),limit=a["difference"][None])


def stats(a):
    if not a.size:
        return {"n":0}
    if not np.isfinite(a).all():
        raise ValueError("Invalid observations")
    return dict(n=int(a.size),mean=float(a.mean()),median=float(np.median(a)),
                p90=float(np.quantile(a,.9)),p95=float(np.quantile(a,.95)),over5=float((a>5.).mean()))


def report(rows):
    z = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    valid = z["available"]
    paired = z["delta_ok"]
    moved = z["truth_mm"]>5.
    changed = z["response_mm"]>5.
    return dict(episodes=len(rows),decisions=len(valid),limits=z["limit"].max(0).tolist(),
                start=stats(z["initial_mm"][z["first"]]),starts=int(z["first"].size),
                readings=int(valid.size),coverage=float(valid.mean()),response_coverage=float(paired.mean()),
                intended=stats(z["truth_mm"].ravel()),retained_motion=stats(z["truth_mm"][valid]),
                median_visible_change=stats(z["change_mm"][valid]),
                depth=stats(z["view_mm"][valid]),plane=stats(z["plane_mm"][valid]),
                action_effect=stats(z["delta_mm"][paired]),changed_action_effect=stats(z["delta_mm"][paired&changed]),
                moved_count=int(moved.sum()),change_when_moving=stats(z["change_mm"][valid&moved]),
                stationary=stats(z["change_mm"][valid&~moved]),
                changed=int(changed.sum()),changed_visible=int((paired&changed).sum()))


def audit(root,profile=0,partial=False):
    spec,_ = data.protocol(root/"midpoint")
    out = dict(protocol=spec,profile=profile,code=sha(__file__),phase="train")
    for label in ORIGINS:
        paths = [p for p in data.files(root,"train")[1] if p.name.startswith(label+"-")]
        if partial:
            paths = [p for p in paths if all((root/t/p.name).is_file() for t in ("wrist","midpoint"))]
        if not paths:
            continue
        r = report([quality(root,p.name,spec,profile) for p in paths])
        out[label] = r
        print(label,r["decisions"],r["readings"],r["coverage"],r["limits"],flush=True)
        for k in ("start","median_visible_change","depth","plane","action_effect","changed_action_effect"):
            print(k,r[k],flush=True)
    if not partial:
        dest = root/"stereo"
        dest.mkdir(exist_ok=True)
        (dest/("measurements-"+str(profile)+".json")).write_text(json.dumps(out,allow_nan=False,indent=1)+"\n")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--profile",choices=(0,1),type=int,default=0)
    p.add_argument("--partial",action="store_true")
    a = p.parse_args()
    audit(a.root,a.profile,a.partial)
