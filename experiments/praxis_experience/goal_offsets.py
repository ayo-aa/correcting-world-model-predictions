"""Compare action-specific forecasts on goals that specify a relative change.

An offset is the desired change in body position relative to the endpoint
of the unmodified Praxis command. The unknown position of that endpoint
never reaches the selector. The controller receives a direction and distance,
then compares predicted differences between each candidate and the original.
The menu, targets, and underlying forecasts stay fixed within each comparison.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

import goal_coordinates as goals
import stereo_score as double
from midpoint_score import probability
from midpoint_update import length
from reliability_ranking import group_matrix,summarize
from loop_plan import sha
from image_tracks import project


SINGLE = ("current","local","observed","visual","surprise","gate","video","matched")
STEREO = ("current","local","history","prior","error","surprise","visual","screen","grip","drop")
OFFSET = ("axis5","axis15","axis30")
MENUS = ("large","small","all","arms")
COMPARISONS = (("one-local","one-current"),("one-observed","one-current"),
               ("one-surprise","one-visual"),("one-video","one-matched"),
               ("two-local","two-current"),("two-history","two-current"),
               ("two-error","two-prior"),("two-surprise","two-visual"),
               ("two-history","two-screen"),("two-history","two-drop"),
               ("two-history","one-observed"),("two-current","one-current"))


def spec(root):
    info = dict(parent=double.plan(root),source=sha(__file__),single=SINGLE,stereo=STEREO,
                menus=MENUS,comparisons=COMPARISONS,targets=OFFSET,
                question="Can a model predict and use the consequence of an action change? "
                         "The origin cancels from every comparison.",
                views="One means an output in exterior image coordinates. The input contains both views. "
                      "Two means a predicted 3D motion learned from stereo observations.",
                fixed="Give each method a desired change from the original command in millimeters. "
                      "The image method projects that offset at the measured hand. Only an evaluator "
                      "can see the actual endpoint of the original command. Score by true Euclidean distance.",
                limits="Report an evaluator with exact image endpoints and target, and the best physical outcome. "
                       "The exact image score is a reference for the image decision rule.",
                menu="Pool unchanged with the 24 larger and 22 smaller changes. Also test each menu separately "
                     "and a menu of 12 signed arm adjustments with the original finger commands.")
    path = root/"stereo/offsets.json"
    content = json.dumps(info,sort_keys=True,indent=1)+"\n"
    if not path.exists():
        path.write_text(content)
    if path.read_text()!=content:
        raise ValueError("Changed relative goal test")
    return sha(path)


def relative(y):
    return y-y[:,:1]


def join(a,b,level):
    if a.ndim!=4 or b.ndim!=4 or (a.shape[1],b.shape[1])!=(25,23):
        raise ValueError("Two complete action menus required")
    if level=="large":
        return a
    if level=="small":
        return b
    if level=="all":
        return np.concatenate([a,b[:,1:]],1)
    if level=="arms":
        return np.concatenate([a[:,:7],b[:,1:7]],1)
    raise ValueError("Unknown action menu")


def score(estimate,wanted,loss,mask):
    """Compute one row per initial decision including all six directions."""
    z = length(relative(estimate)[:,:,None]-wanted[:,None])
    if z.shape!=loss.shape or not np.isfinite(loss).all():
        raise ValueError("Need one physical outcome per candidate")
    choose = probability(z)
    return goals.average((choose*loss).sum(1),mask)


def predictions(root,tag,d,design,profile):
    files = {}
    bank = {}
    for kind,folder,allow in (("one","midpoint-results",SINGLE),("two","stereo",STEREO)):
        path = root/folder/(tag+"-"+design+"-"+str(profile)+".npz")
        files[kind] = sha(path)
        with np.load(path,allow_pickle=False) as f:
            for k,v in d.items():
                np.testing.assert_array_equal(f[k],v)
            pair = [f[k+("pred" if kind=="one" else "_pred")] for k in ("large","small")]
            for name in allow:
                j = list(f["methods"]).index(name)
                bank[kind+"-"+name] = tuple(x[:,j] for x in pair)
    return files,bank


def run(root,phase,design="random",profile=0):
    protocol = spec(root)
    d,x,q,y = goals.data.load(root,phase,profile)
    units,w = group_matrix(d["task"],d["scene"],d["task"] if phase=="held" else d["scene"])
    tag = phase if phase!="source" else phase+"-"+str(len(d["scene"])//4)
    inputs,bank = predictions(root,tag,d,design,profile)
    start,_,initial = goals.auxiliary(root,phase,d,x,q)
    j = goals.calibration(start)[0]
    table = {}
    targets = goals.goals(y["large"]["physical"])
    mask = y["large"]["mask"]
    for menu in MENUS:
        xyz = join(y["large"]["physical"],y["small"]["physical"],menu)
        img = join(y["large"]["truth"],y["small"]["truth"],menu)
        base = initial[:,None]+xyz[:,:1]*.001
        for key in OFFSET:
            goal = targets[key]
            target = goals.transform(j,goal)
            mm = length(relative(xyz)[:,:,None]-goal[:,None])
            ideal = project(base+goal*.001)-project(base)
            a = dict(keep=goals.average(mm[:,0],mask),best=goals.average(mm.min(1),mask),
                     image=score(img,ideal,mm,mask),linear=score(img,target,mm,mask))
            for name,(u,v) in bank.items():
                wanted = target if name.startswith("one-") else goal
                rows = [score(join(i,k,menu).astype(float),wanted,mm,mask)
                        for i,k in zip(u,v,strict=True)]
                a[name] = np.mean(rows,axis=0)
                a[name+"__keep"] = a[name]-a["keep"]
            for i,k in COMPARISONS:
                a[i+"__"+k] = a[i]-a[k]
            table[menu+"_"+key] = a
            print(menu,key,np.round([w.mean(0).dot(a[b]) for b in
                  ("keep","best","image","one-current","one-local","two-current",
                   "two-history","two-local","two-screen","two-drop")],3),flush=True)
    for i,k in (("all","arms"),("all","large"),("all","small"),("small","large")):
        for key in OFFSET:
            a,b = table[i+"_"+key],table[k+"_"+key]
            table[i+"__"+k+"_"+key] = {name:a[name]-b[name] for name in a if "__" not in name}
    bundle = dict(protocol=protocol,phase=phase,units=units.tolist(),design=design,profile=profile,files=inputs,
                  results=summarize(table,w,phase in ("eval","held")))
    path = root/"stereo"/("offsets-"+tag+"-"+design+"-"+str(profile)+".json")
    path.write_text(json.dumps(bundle,indent=1,allow_nan=False)+"\n")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("phase",choices=("pilot","eval","held","source","plan"))
    p.add_argument("--design",default="random",choices=("random","native"))
    p.add_argument("--profile",default=0,type=int,choices=(0,1))
    a = p.parse_args()
    if a.phase=="plan":
        spec(a.root)
    else:
        run(a.root,a.phase,a.design,a.profile)
