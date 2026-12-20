"""Test transfer of a motion error through a three-dimensional action model.

The base and updated forecasters see the same selected training outcomes.
The matched exact control changes only what supervises the fit. It never
feeds simulator positions into a policy at prediction time.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

import goal_coordinates as goals
from loop_plan import sha
from midpoint_score import pair_ids, probability, reduce_body
from midpoint_update import SEEDS,TREES,length
from reliability_ranking import group_matrix, report
import stereo_observations as images
import stereo_update as model

CASES = ("random","native","exact")
PAIRS = (("local","current"),("shrink","current"),("local","shift"),("local","raw"),
         ("history","current"),("error","history"),("error","prior"),("visual","history"),
         ("surprise","visual"),("surprise","history"),("local","history"),("current","screen"),
         ("current","drop"),("history","screen"),("history","drop"),("history","grip"),
         ("local","screen"),("follow","screen"))
OUTPUTS = ("native","effect","arm","grip","magnitude","followed",
           "teacher","hold","axis5","axis15","axis30","benefit","damage","severe")
METRICS = ("teacher","hold","axis5","axis15","axis30")
assert goals.GOALS==METRICS


def plan(root):
    out = root/"stereo"
    out.mkdir(exist_ok=True)
    files = ("stereo_observations.py","stereo_update.py","stereo_score.py","wrist_pose.py",
             "sensor_geometry.py","motion_baseline.py","continuation_learning.py")
    z = dict(parent=goals.design(root),code={k:sha(Path(__file__).with_name(k)) for k in files},
             tasks="Two source tasks and sixteen held tasks. Score each named red, green and blue body.",
             training="One camera outcome per decision for 1020 decisions on 64 training episodes. "
                      "Compare random and native practice. Match selected actions and valid observations "
                      "for an additional exact training control. Limit each learner to its own selection.",
             methods=model.MODELS, comparisons=PAIRS, practices=CASES, seeds=SEEDS,trees=TREES,
             scale=model.NOISE_MM,outputs=OUTPUTS,targets=METRICS,measurement="mm",
             local="Estimate change in coupling as the measured displacement error projected onto "
                   "the measured finger travel from step 3 to step 9. Regularize at six millimeters. "
                   "Apply that estimate to the upcoming gated command. An additional fitted version "
                   "estimates a global multiplier on four training folds.",
             primary="Test local against current on the effect of a command change and physical goal "
                     "error. Test direct history against the same reference. Report both menus.",
             goals="Supply the desired 3D displacement. For each named body choose one command. "
                   "The teacher comes from the other menu. Test hold and six fixed axis goals separately.",
             inference="Keep all observations per layout together for source and all observations per "
                       "task together for transfer. Average losses over five fits before resampling. "
                       "Interpret source comparisons as exploratory.")
    p = out/"plan.json"
    content = json.dumps(z,sort_keys=True,indent=1)+"\n"
    if not p.exists():
        p.write_text(content)
    if p.read_text()!=content:
        raise ValueError("Changed three-dimensional comparison")
    return sha(p)


def exact(root,d,choice,measurement):
    """Return privileged training values on the identical, visible chosen actions."""
    keys,obs = [],[]
    j = 0
    for path in images.data.files(root,"train")[1]:
        ref = root/"continuation-archive"/path.name
        with np.load(ref,allow_pickle=False) as z:
            positions = z["positions"]
            for i,c in enumerate(z["call"]):
                keys.append((str(z["task"]),int(z["scene"]),int(c)))
                a = int(choice[j])
                ids = images.data.bodies(z["objects"])
                pos = positions[i,a]
                value = (pos[6]-pos[0])[np.maximum(ids,0)]*1000.
                if np.any(measurement["valid"][j]&(ids<0)):
                    raise ValueError("A measured color has no physical assignment")
                obs.append(value)
                j += 1
    if keys!=list(zip(d["task"],d["scene"],d["call"],strict=True)):
        raise ValueError("Misaligned teacher cases")
    ok = measurement["valid"]
    return dict(valid=ok,change=np.where(ok[...,None],np.stack(obs),0.))


def train(root,design,profile,partial=False):
    d,x,actions,_ = images.data.load(root,"train",profile)
    path = images.requests(root,"train",d,x,actions)
    z,check = images.outcomes(root,d,x,profile)
    print("Calibration maxima",check,"train",len(d["task"]),flush=True)
    fits,log = [],[]
    for seed in SEEDS[:1 if partial else None]:
        choice = model.exposure(d,seed,"random" if design=="exact" else design)
        labels = model.selected(z,choice)
        if design=="exact":
            labels = exact(root,d,choice,labels)
        f = model.fit(d,x,actions["large"],path,choice,labels,seed,10 if partial else TREES)
        fits.append(f)
        log.append(dict(seed=seed,fraction=f.fraction,visible=int(labels["valid"].sum())))
        print(log[-1],flush=True)
    return fits,log


def evaluate(pred,truth,goal,cost,level):
    mask = truth["mask"]
    y = truth["physical"]
    if y.shape!=pred.shape or y.shape[-2:]!=(3,3) or not np.isfinite(pred).all():
        raise ValueError("Need finite displacements per candidate and body")
    arm,grip = pair_ids(level)
    def avg(x):
        return reduce_body(x,mask)
    def effects(a):
        return a[:,1:]-a[:,:1]
    def difference(a,i):
        return avg(length(a[:,i[:,0]]-a[:,i[:,1]]).mean(1))
    diff = pred-y
    r = dict(native=avg(length(diff[:,0])),effect=avg(length(effects(diff)).mean(1)),
             arm=difference(diff,arm),grip=difference(diff,grip),
             magnitude=avg(length(effects(y)).mean(1)),followed=avg(length(effects(pred)).mean(1)))
    for key in METRICS:
        p = probability(length(pred[:,:,None]-goal[key][:,None]))
        r[key] = goals.average((p*cost[key]).sum(1),mask)
        if key=="teacher":
            saved = p
    gap = cost["teacher"]-cost["teacher"][:,:1]
    for k,z in (("benefit",gap<-1.e-7),("damage",gap>1.e-7),("severe",gap>5.)):
        r[k] = goals.average((saved*z).sum(1),mask)
    assert tuple(r)==OUTPUTS
    return np.column_stack(list(r.values()))


def summarize(table,w,bootstrap):
    z = dict(zip(model.MODELS,table.mean(0),strict=True))
    for a,b in PAIRS:
        z[a+"__"+b] = z[a]-z[b]
    return {k:dict(zip(OUTPUTS,report(np.einsum("in,nk->ik",w,a),bootstrap),strict=True))
            for k,a in z.items()}


def evaluate_phase(root,phase,profile,design,fits,log,spec,partial):
    d,x,q,y = images.data.load(root,phase,profile)
    path = images.requests(root,phase,d,x,q)
    unit,w = group_matrix(d["task"],d["scene"],d["task"] if phase=="held" else d["scene"])
    results = dict(protocol=spec,n=len(d["scene"]),units=unit.tolist(),training=log,
                   phase=phase,design=design,profile=profile)
    scores = dict(**d,protocol=spec,methods=model.MODELS,metrics=OUTPUTS)
    for level,alt in (("large","small"),("small","large")):
        g = goals.goals(y[alt]["physical"])
        c = goals.costs(y[level]["physical"],g)
        by_seed,bank = [],[]
        for f in fits:
            out = f.evaluate(x,q[level],path[level],path["past"])
            np.testing.assert_allclose(out["screen"],goals.observable_gate(
                x,q[level],images.observe(x)["tip"][:,-1],path[level]),atol=1.e-7)
            by_seed.append(np.stack([evaluate(out[k],y[level],g,c,level) for k in model.MODELS]))
            bank.append(np.stack(list(out.values())).astype(np.float32))
        z = np.stack(by_seed)
        result = summarize(z,w,phase in ("held","eval") and not partial)
        results[level] = result
        scores[level] = z
        scores[level+"_pred"] = np.stack(bank)
        for label in ("rest","screen","drop","current","history","local","error","surprise"):
            print(phase,level,label,[round(result[label][i][0],4) for i in ("effect","teacher","axis15","hold")],
                  flush=True)
    if not partial:
        tag = phase if phase!="source" else phase+"-"+str(len(d["task"])//4)
        file = root/"stereo"/(tag+"-"+design+"-"+str(profile))
        file.with_suffix(".json").write_text(json.dumps(results,allow_nan=False,indent=1)+"\n")
        np.savez_compressed(file.with_suffix(".npz"),**scores)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("phases",nargs="+",choices=("plan","pilot","eval","source","held"))
    p.add_argument("--design",default="random",choices=CASES)
    p.add_argument("--profile",type=int,choices=(0,1),default=0)
    p.add_argument("--partial",action="store_true")
    a = p.parse_args()
    if a.partial and a.phases!=["pilot"]:
        raise ValueError("Use development tests only for an abbreviated fit")
    code = "" if a.partial else plan(a.root)
    if a.phases!=["plan"]:
        fits,log = train(a.root,a.design,a.profile,a.partial)
        for phase in a.phases:
            evaluate_phase(a.root,phase,a.profile,a.design,fits,log,code,a.partial)
