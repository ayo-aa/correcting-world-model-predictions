"""Measure action effects and goal choices in the same simulator continuations.

The teacher's movement belongs to the other set of commands. Only a desired
two-dimensional displacement is visible to the chooser, which selects
from a separate collection. The evaluator uses physical positions in three
dimensions to check the movements subsequently chosen for each target.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

import midpoint_data as data
import midpoint_update as model
from midpoint_update import length
from reliability_ranking import group_matrix, report
from reliability_contrast import directed
from loop_plan import sha

CONTRASTS = (("local","current"),("local","common"),("shrink","current"),
             ("local","camera"),("video","matched"),("observed","current"),
             ("visual","observed"),("surprise","observed"),("surprise","visual"),
             ("predicted","observed"),("residual","predicted"),("residual","observed"),
             ("local","observed"),("local","gate"),("observed","gate"),
             ("current","gate"),("episode","local"),("episode","current"),("fast","episode"))
TESTS = ("large","small")
OUTCOMES = ("native","effect","arm","grip","direction","goal_mm","regret_mm","goal_px",
            "changed","helped","hurt","hurt5","still_mm","still_px")


def plan(root):
    dest = root/"midpoint-results"
    dest.mkdir(exist_ok=True)
    label,_ = data.protocol(root/"midpoint")
    names = ("midpoint_data.py","midpoint_update.py","midpoint_score.py","gentle_data.py",
             "reliability_contrast.py","reliability_ranking.py","response_score.py")
    cfg = dict(label=label,code={k:sha(Path(__file__).with_name(k)) for k in names},
               observations=data.IMAGES,forecast=data.IMAGINED,cut=data.CUT,horizon=data.AHEAD,
               large=data.GRID,small=data.small.GRID,contrast=CONTRASTS,metrics=OUTCOMES,
               seeds=model.SEEDS,trees=model.TREES,forget=model.FORGET,
               variance=model.SIGMA**2,prior=model.ALPHA,views=model.VIEWS,
               reference="https://arxiv.org/abs/2612.22378",
               method="The learner receives one camera outcome per training decision. On the test episode, "
                      "an executed interval supplies one observed change from step three through step nine. "
                      "Apply recursive least squares with projected gripper geometry. Learn and evaluate "
                      "the earlier and later forecasts at a common horizon of six steps.",
               primary="Compare local adaptation with the current measurement and action model. Measure the "
                       "error of the difference between a new movement and the original proposal, and "
                       "physical error under goal choice. Analyze large and small changes separately.",
               comparisons="Use the same model and geometry with an additive prediction error or the raw "
                           "observation. Compare the forecast errors of the learned action model and the "
                           "Praxis video using matched observability. Compare learned corrections against "
                           "direct history and equal-information controls.",
               choice="Use each projected displacement from the other command set as a target. Drop its "
                      "unchanged index. Include the original in the selectable menu. Prefer the original "
                      "in a tie, then average tied alternatives. Score all assigned mobile RGB bodies. "
                      "Keep physically duplicate effects in the primary estimate.",
               units="Average actions, colors, repeated draws, calls and layouts within task. Average the "
                     "scores of five separate fitted learners. Resample paired layouts for the 16 source "
                     "evaluation episodes and tasks for the 16-task transfer study. These intervals describe "
                     "evaluation variation conditional on the training data.",
               analysis="Native training is an additional comparison. All tests on the two source tasks are "
                        "exploratory. Require 384 distinct draws from 96 decisions on the other tasks. "
                        "Use continuous past experience only in chronological H100 recordings.")
    p = dest/"design.json"
    s = json.dumps(cfg,indent=2,sort_keys=True)+"\n"
    if not p.exists():
        p.write_text(s)
    if p.read_text()!=s:
        raise ValueError("Changed experiment")
    return sha(p)


def pair_ids(level):
    if level not in TESTS:
        raise ValueError(level)
    blocks = 4 if level=="large" else 3
    arms = np.arange(1,1+6*blocks).reshape(-1,2)
    fingers = np.column_stack([np.arange(1,7)+6*(blocks-2),np.arange(1,7)+6*(blocks-1)])
    grid = np.array(data.GRID if level=="large" else data.small.GRID)
    np.testing.assert_array_equal(grid[arms[:,0],0],grid[arms[:,1],0])
    np.testing.assert_array_equal(grid[fingers[:,0],1],grid[fingers[:,1],1])
    return arms,fingers


def probability(scores):
    """Each decision has one row per candidate, goal and object color."""
    if scores.ndim!=4 or not np.isfinite(scores).all() or not scores.shape[1]:
        raise ValueError("Require finite scores")
    win = scores <= scores.min(1,keepdims=True)+1.e-10
    win[:,1:] &= ~win[:,:1]
    return win/win.sum(1,keepdims=True)


def select(pred,goals):
    """No target index, matching command, physical label or task enters the choice."""
    if (pred.ndim!=4 or goals.ndim!=4 or pred.shape[2:]!=(3,2)
            or goals.shape[2:]!=(3,2) or len(pred)!=len(goals)):
        raise ValueError("Expect three two-dimensional target displacements")
    return probability(length(pred[:,:,None]-goals[:,None]))


def physical_cost(actual,teacher):
    pose, other = actual["physical"],teacher["physical"][:,1:]
    truth, target = actual["truth"],teacher["truth"][:,1:]
    np.testing.assert_array_equal(actual["mask"],teacher["mask"])
    mm = length(pose[:,:,None]-other[:,None])
    px = length(truth[:,:,None]-target[:,None])
    return mm,px,target


def reduce_body(z,mask):
    if z.ndim!=2 or z.shape!=mask.shape or not np.all(mask.any(1)):
        raise ValueError("Need at least one named mobile body")
    return (z*mask).sum(1)/mask.sum(1)


def evaluate(pred, actual, costs, level):
    mm,px,target = costs
    y,mask = actual["truth"],actual["mask"]
    if pred.shape!=y.shape or not np.isfinite(pred).all():
        raise ValueError("Need one forecast per intervention")
    average = lambda v:reduce_body(v,mask)
    arms,grip = pair_ids(level)
    def gap(a, pairs):
        return a[:,pairs[:,1]]-a[:,pairs[:,0]]
    diff = pred-y
    arm = average(length(gap(diff,arms)).mean(1))
    finger = average(length(gap(diff,grip)).mean(1))
    ds,ys = (a[:,1:]-a[:,:1] for a in (pred,y))
    gain,maximum,_ = directed(ds,ys)
    p = select(pred,target)
    def value(a):
        return average((p*a).sum(1).mean(1))
    distance = value(mm)
    best = average(mm.min(1).mean(1))
    hold = select(pred,np.zeros_like(target[:,:1]))[:,:,0]
    out = dict(native=average(length(diff[:,0])),
               effect=average(length(ds-ys).mean(1)),arm=arm,grip=finger,
               direction=average((maximum-gain).mean(1)),
               goal_mm=distance,regret_mm=distance-best,goal_px=value(px),
               changed=average((1.-p[:,0]).mean(1)),helped=value(mm<mm[:,:1]-1.e-7),
               hurt=value(mm>mm[:,:1]+1.e-7),hurt5=value(mm>mm[:,:1]+5.),
               still_mm=average((hold*length(actual["physical"])).sum(1)),
               still_px=average((hold*length(y)).sum(1)))
    if tuple(out)!=OUTCOMES or np.min(out["regret_mm"]) < -1.e-8:
        raise ValueError("Invalid choice score")
    return np.column_stack(list(out.values()))


def compare(a,b):
    return a+"__"+b


def summarize(keys,table,w,interval):
    means = table.mean(0)
    vals = dict(zip(keys,means,strict=True))
    for a,b in CONTRASTS:
        if a in vals and b in vals:
            vals[compare(a,b)] = vals[a]-vals[b]
    res = {}
    for name,z in vals.items():
        unit = np.einsum("un,nk->uk",w,z)
        if not np.isfinite(unit).all():
            raise ValueError("Nonfinite score")
        res[name] = dict(zip(OUTCOMES,report(unit,interval),strict=True))
    for k in ("arm","effect","grip"):
        np.testing.assert_allclose(res["current"][k][0],res["common"][k][0],atol=1.e-8)
    return res


def study(root,phase,profile,learners,design,identity,partial):
    d,x,q,label = data.load(root,phase,profile)
    episode = model.episode_ids(d) if phase in ("pilot","eval") else None
    grouping = d["task"] if phase=="held" else d["scene"]
    units,w = group_matrix(d["task"],d["scene"],grouping)
    dest = root/"midpoint-results"
    tag = phase if phase!="source" else "source-"+str(len(grouping)//4)
    p = dest/(tag+"-"+design+"-"+str(profile))
    result = dict(protocol=identity,n=len(grouping),phase=phase,design=design,units=units.tolist(),
                  scales=[s.fraction for s in learners])
    saved = dict(protocol=identity,**d,outcomes=OUTCOMES)
    for level,other in (("large","small"),("small","large")):
        truth = label[level]
        costs = physical_cost(truth,label[other])
        scores, predictions = [],[]
        for learner in learners:
            estimates = learner.predict(x,q[level],episode)
            keys = list(estimates)
            scores.append(np.stack([evaluate(pred,truth,costs,level) for pred in estimates.values()]))
            predictions.append(np.stack(list(estimates.values())))
        table = np.stack(scores)
        saved[level+"scores"] = table
        saved[level+"pred"] = np.stack(predictions).astype(np.float32)
        saved["methods"] = keys
        result[level] = summarize(keys,table,w,phase in ("held","eval") and not partial)
        print(phase,level,{k:[round(result[level][k][s][0],4) for s in ("effect","goal_mm")]
                           for k in ("current","observed","local","common","gate","constant")},flush=True)
    if not partial:
        p.with_suffix(".json").write_text(json.dumps(result,indent=1,allow_nan=False)+"\n")
        np.savez_compressed(p.with_suffix(".npz"),**saved)


def run(root,phases,profile,design,partial):
    if partial:
        if phases!=["pilot"]:
            raise ValueError("Development fit allowed on pilot only")
        identity = ""
    else:
        identity = plan(root)
        if phases==["plan"]:
            return
    d,x,q,y = data.load(root,"train",profile,partial)
    trained = []
    for seed in model.SEEDS[:1 if partial else None]:
        fit,choices = model.fit(d,x,q["large"],y["large"],seed,design,trees=10 if partial else model.TREES)
        print(seed,len(choices),fit.fraction,flush=True)
        trained.append(fit)
    for phase in phases:
        study(root,phase,profile,trained,design,identity,partial)


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("phases",nargs="+",choices=("plan","pilot","eval","source","held"))
    ap.add_argument("--profile",type=int,choices=(0,1),default=0)
    ap.add_argument("--design",choices=("random","native"),default="random")
    ap.add_argument("--partial",action="store_true")
    a = ap.parse_args()
    run(a.root,a.phases,a.profile,a.design,a.partial)
