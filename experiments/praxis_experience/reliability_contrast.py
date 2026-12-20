"""Separate useful prediction of a scene from prediction of an action difference.

In each test pair two forecasters see the same starting observation. The
difference between their two outputs is directly testable in simulator forks.
For a uniformly random unit vector in the exterior image plane, integrate the
expected progress gained by choosing one of the two movements exactly.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from color_evidence import describe, PROFILES
from cross_score import PAIRS, plan as upstream
from image_tracks import project
from loop_plan import NEW_TASKS, ORIGINS
from reliability_capture import sha, TIMES
from reliability_objects import (read, information, observations, regress, plan as source_plan,
                                 features, permitted, algorithm, source, part, weights, change)
from reliability_transfer import branch, concatenate, PINCH
from reliability_ranking import group_matrix, summarize
from response_score import stable_mix

COLORS = {"red_cube":0, "green_block":1, "blue_peg":2, "blue_block":2, "button":0}
OTHER = ("yellow_block","purple_block")
INPUTS = ("stationary","praxis","hand","video","command","joint","scaled")
COMPARISONS = (("joint","command"), ("joint","video"), ("joint","hand"),
               ("joint","praxis"), ("joint","stationary"), ("scaled","joint"))
FACTORS = ("action","video","repeat")


def plan(root):
    p = root/"reliability-analysis/contrast-plan.json"
    info = dict(parent=source_plan(root), code=sha(__file__), colors=COLORS, untracked=OTHER,
        profiles=PROFILES, primary_profile=0, task_list=NEW_TASKS, time=TIMES,
        method=INPUTS, comparisons=COMPARISONS, factors=FACTORS, pairs=PAIRS,
        primary="Given identical imagined video, compare mean squared error of the action difference "
                "for a joint predictor and a command predictor, across tasks excluded from training.",
        additive="The squared error of the two predictions equals the squared error of their mean "
                 "plus one quarter of the squared error of their difference, when averaging over both actions.",
        decision="Draw a target direction uniformly on the unit circle after prediction. "
                 "Evaluate exact expected additional progress from choosing the predicted better movement, "
                 "relative to a uniform choice. Also compare using commanded fingertip movement.",
        domain="Image-plane displacements of all red, green and blue bodies. Give all bodies and times equal "
               "weight within each action pair, then calls, scenes and tasks. Include occluded objects.",
        granularity="Check only changes over 5 mm separately using the same physical body across branches.",
        checks="Repetition, second color detector, change the video noise, no-motion and no-command baselines.",
        inference="Within each task, average the three layouts and two initial histories. Resample whole tasks.",
        scope="Diagnostic using counterfactual action samples. This assesses short-horizon motion. "
              "A one-step directional goal tests whether displacement information helps select between two actions.",
        split="The H100 training set is the only source of fit examples. The two training tasks supply CPU "
              "pilots. Wait for all 108 recordings before evaluating the 16 additional tasks.")
    content = json.dumps(info,indent=2,sort_keys=True)+"\n"
    if p.exists() and p.read_text()!=content:
        raise ValueError("Different contrast study")
    if not p.exists():
        p.write_text(content)
    return sha(p)


def bodies(names):
    index = np.full(3,-1,int)
    for j,name in enumerate(names):
        if name in OTHER:
            continue
        color = COLORS[name]
        if index[color] != -1:
            raise ValueError("One color cannot uniquely identify these bodies")
        index[color] = j
    if max(index)<0:
        raise ValueError("No predeclared color assignment")
    return index


def endpoints(x, names):
    """Match color to a mobile body only in the evaluator."""
    ix = bodies(names)
    mask = ix >= 0
    a = x[:,[0,*TIMES]][:,:,np.maximum(ix,0)]
    if a.shape != (5,4,3,3):
        raise ValueError("Missing task endpoint")
    np.testing.assert_array_equal(a[:,0],np.broadcast_to(a[0,0],a[:,0].shape))
    xyz = 1000.*(a[:,1:]-a[:,:1])
    screen = project(a)
    return screen[:,1:]-screen[:,:1], xyz, mask


def directed(estimate, actual):
    """Integrate a binary choice for an unknown uniformly distributed direction."""
    if (actual.shape != estimate.shape or actual.shape[-1] != 2 or
            not np.isfinite([estimate,actual]).all()):
        raise ValueError("Supply paired two-dimensional motion predictions")
    n = np.linalg.norm(estimate,axis=-1)
    r = np.linalg.norm(actual,axis=-1)
    inner = np.sum(estimate*actual,axis=-1)
    gain = np.divide(inner,n,out=np.zeros_like(n,dtype=float),where=n>0.)/np.pi
    maximum = r/np.pi
    cosine = np.divide(gain,maximum,out=np.zeros_like(gain),where=maximum>0.)
    match = 1.-np.arccos(np.clip(cosine,-1.,1.))/np.pi
    return gain,maximum,match


def decomposition(pred,truth):
    if pred.shape!=truth.shape or truth.shape[-1]!=2 or truth.shape[0]!=2:
        raise ValueError("Require a pair of aligned predictions")
    err = pred-truth
    combined = np.mean(np.sum(err**2,axis=-1),axis=0)
    mean = np.sum(err.mean(0)**2,axis=-1)
    difference = np.sum((err[1]-err[0])**2,axis=-1)
    np.testing.assert_allclose(combined,mean+difference/4.,atol=1.e-10,rtol=1.e-10)
    return combined,mean,difference


def read_branches(root, full):
    audit = root/"cross-audit"
    protocol = upstream(audit)
    paths = [p for p in sorted((root/"cross").glob("*.npz")) if full or p.name.split("-")[0] in ORIGINS]
    if not paths or (full and len(paths)!=108):
        raise ValueError("Need the entire set for transfer, or at least one source-task pair for the pilot")
    parts, frames = [], []
    for path in paths:
        data = branch(path,audit,protocol)
        parts.append(data)
        with np.load(path, allow_pickle=False) as f:
            start = describe(f["initial_camera"])[:,0]
            guess = np.stack([[describe(img)[:,0] for img in p[:3]] for p in f["imagined"]])
            y,xyz,mask = endpoints(f["positions"],f["objects"])
            frames.append((np.repeat(start[None],5,axis=0),guess,y,xyz,mask,len(f["objects"])))
    d = concatenate(parts)
    now, pred, truth, physical, include, n = (np.stack(v) for v in zip(*frames,strict=True))
    return d,now,pred,truth,physical,include,n


def command_free(x, start, proposed):
    """Remove the entire action path, with the current state and video retained."""
    p = information(start,proposed,x)["visual"]
    n0,n1 = x["state"].shape[1],x["command"].shape[1]
    np.testing.assert_array_equal(x["state"],x["command"][:,:n0])
    return np.concatenate([p[:,:,:n0],p[:,:,n1:]],axis=-1)


def learn_no_command(raw, inputs, w, start, proposal, test):
    train = command_free(inputs,*raw[:2]).reshape(len(w)*3,-1)
    query = command_free(test,start,proposal).reshape(len(start)*3,-1)
    measured = observations(raw)
    predictions = []
    for j in range(len(TIMES)):
        valid = measured["tracked"][:,j]
        target = measured["actual"][:,j][valid]
        weight = np.broadcast_to(w[:,None],valid.shape)[valid]
        model = algorithm(train[valid.ravel()],target,weight)
        predictions.append(model.predict(query).reshape(len(start),3,2))
    return np.stack(predictions,axis=1)*(start[:,None,:,0:1]>0.)


def predict(train,raw,d,now,pred):
    fit = features(permitted(train))
    query = features(permitted(d))
    u = information(*raw[:2],fit)
    v = information(now,pred,query)
    measured = observations(raw)
    w = weights(train)
    reg = regress(now,measured,v,u,w)
    delta,visible = change(now,pred)
    cmd = d["commands"][:,np.array(TIMES)-1].astype(float)
    tip = cmd[:,:,:3]+PINCH*cmd[:,:,[5,8,11]]
    from scipy.spatial.transform import Rotation
    hand = d["palm"].astype(float)
    start = hand[:,:3]+PINCH*Rotation.from_quat(hand[:,3:7],scalar_first=True).as_matrix()[:,:,2]
    hand_move = project(tip)-project(start)[:,None]
    estimates = dict(stationary=np.zeros_like(delta),praxis=delta,
        hand=np.broadcast_to(hand_move[:,:,None],delta.shape),
        video=learn_no_command(raw,fit,w,now,pred,query),
        command=reg["direct_state"],joint=reg["direct_visual"],scaled=delta*reg["visual"][...,None])
    assert tuple(estimates)==INPUTS
    result = {k:x.reshape(-1,5,3,3,2) for k,x in estimates.items()}
    for k,x in result.items():
        np.testing.assert_array_equal(x[:,0],x[:,4])
    for k in ("video","stationary","praxis"):
        for a,b in PAIRS["action"]:
            np.testing.assert_array_equal(result[k][:,a],result[k][:,b])
    return result,visible.reshape(-1,5,3,3)


def measure(pred,truth,physical,include,pair):
    a,b = pair
    p = pred[:,[a,b]].swapaxes(0,1)
    y = truth[:,[a,b]].swapaxes(0,1)
    total, center, diff = decomposition(p,y)
    dz = y[1]-y[0]
    dp = p[1]-p[0]
    delta = np.linalg.norm(physical[:,b]-physical[:,a],axis=-1)
    gain,maximum,credit = directed(dp,dz)
    def reduce(x):
        mask = np.broadcast_to(include[:,None],x.shape)
        return (x*mask).sum((1,2))/mask.sum((1,2))
    active = delta>5.
    return dict(total=reduce(total),center=reduce(center),difference=reduce(diff),
                absolute=reduce(np.linalg.norm(y-p,axis=-1).mean(0)),
                contrast=reduce(np.sqrt(diff)),progress=reduce(gain),maximum=reduce(maximum),
                credit=reduce(credit),measured=reduce(np.linalg.norm(dz,axis=-1)),
                predicted=reduce(np.linalg.norm(dp,axis=-1)),
                active=reduce(active),active_gain=reduce(active*gain),active_max=reduce(active*maximum))


def panel(estimates,truth,physical,include,contrast):
    rows = {}
    for key,pred in estimates.items():
        x = [measure(pred,truth,physical,include,pair) for pair in PAIRS[contrast]]
        rows[key] = {k:np.stack([z[k] for z in x]).mean(0) for k in x[0]}
    for a,b in COMPARISONS:
        rows[a+"-"+b] = {k:v-rows[b][k] for k,v in rows[a].items()}
    return rows


def run(root,mode):
    spec = plan(root)
    print("Protocol",spec,flush=True)
    if mode=="plan":
        return
    full = mode=="complete"
    base = source(root)
    train = part(base,"train")
    d,now,proposal,truth,physical,present,n = read_branches(root,full)
    if not set(train["scene"]).isdisjoint(d["scene"]):
        raise ValueError("Training and test overlap")
    out = root/"reliability-analysis"
    for profile in range(len(PROFILES)):
        raw,_ = read(root,train,profile,False)
        view = now[:,:,profile].reshape(-1,3,8)
        future = proposal[:,:,:,profile].reshape(-1,3,3,8)
        predicted,seen = predict(train,raw,d,view,future)
        for group in (("source","held") if full else ("source",)):
            key = d["split"][::5]==group
            t,s,c = [d[k][::5][key] for k in ("task","scene","call")]
            if full:
                units,w = group_matrix(t,s,t if group=="held" else s)
                assert len(t)==(96 if group=="held" else 12)
            else:
                units,w=np.array(["partial"]),stable_mix(t,s,len(t))[None]
            est = {k:v[key] for k,v in predicted.items()}
            valid = np.broadcast_to(present[key][:,None,None],seen[key,:4].shape)
            summaries = {}
            for factor in FACTORS:
                z = panel(est,truth[key],physical[key],present[key],factor)
                if factor=="repeat":
                    for k in INPUTS:
                        np.testing.assert_array_equal(z[k]["difference"],0.)
                summaries[factor] = summarize(z,w,full and factor!="repeat")
            name = f"branches-{group}-{profile}"+("" if full else "-partial")
            meta = dict(tasks=sorted(set(map(str,t))),groups=units.tolist(),protocol=spec,calls=len(t),
                        bodies=int(n[key].sum()), scored=int(present[key].sum()), observations=int(valid.sum()),
                        tracked=int((valid&seen[key,:4]).sum()), stats=summaries)
            (out/(name+".json")).write_text(json.dumps(meta,indent=1,allow_nan=False)+"\n")
            np.savez_compressed(out/(name+".npz"),spec=spec,task=t,scene=s,call=c,present=present[key],
                                physical=physical[key],truth=truth[key],seen=seen[key],**est)
            print(group,profile,len(t),{k:np.round([z[v][0] for v in
                  ("absolute","difference","progress","maximum")],4).tolist()
                  for k,z in summaries["action"].items() if k in INPUTS},flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("mode",choices=("plan","pilot","complete"))
    args=ap.parse_args()
    run(args.root,args.mode)
