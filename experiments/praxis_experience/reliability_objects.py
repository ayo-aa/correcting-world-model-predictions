"""Compare scene-wide forecast adjustment with object-specific image feedback.

The training signal is the observed path of a colored region. The evaluator
projects the simulator's actual body origin to the exterior camera. Each
object and each instant receives its own displacement prediction. Inputs to
the fit exclude task identifiers, scene identifiers, body poses and outcomes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from color_evidence import FIELDS, PROFILES, TRACK_TIMES
from image_tracks import project
from reliability_capture import TIMES, sha
from reliability_memory import plan as memory_plan
from reliability_ranking import group_matrix, summarize
from reliability_scale import ratio, weights, source, part, algorithm, features, permitted
from loop_plan import ORIGINS

HORIZONS = [TRACK_TIMES.index(t) for t in TIMES]
FIRST = 3
SHRINK = 4.
RULES = ("stationary","praxis","pixel","switch","object_fixed","object","object_recent",
         "object_donor","object_online","object_full","direct","direct_no_video")
PAIRS = (("pixel","praxis"),("switch","praxis"),("pixel","stationary"),
         ("object_fixed","pixel"),("object","object_fixed"),("object","pixel"),
         ("object","stationary"),("object_recent","object"),("object_recent","object_donor"),
         ("object_online","object"),("object_full","object"),
         ("direct","direct_no_video"),("direct","object"),("direct_no_video","object"))
STATS = ("euclidean","squared","x","y","active_error","active","visible","norm","true_norm")


def plan(root):
    info = dict(parent=memory_plan(root), code=sha(__file__), horizons=TIMES, first=FIRST, shrinkage=SHRINK,
        inputs="Current external and wrist camera summaries, hand, commands and proposed video. "
               "Measure red, green and blue image regions in the exterior camera.",
        train="The first image of each proposal defines reference positions. Train using only the observed "
              "displacement of each visible color segment. Include all three detectors in both tasks.",
        truth="The held-out error is the projected displacement of the simulator body center. "
              "Use the blue peg in insertion and all three blocks in stacking.",
        primary="Average Euclidean pixel error of object-specific scaling versus global pixel scaling.",
        control="Keep each object still. Use unadjusted motion. Optimize one scale per horizon. "
                "Also predict displacements using command and current observations or add estimated motion.",
        history="Compare the first three discrepancies in the same scene, a different same-task scene, "
                "and an update after every movement. Score all at later movements only.",
        missing="Default to zero estimated motion when the imagined or current color is absent for scaling. "
                "Report sensitivity to the second color threshold.",
        limitations="Color displacement is a sensor proxy. Projection tests planar movement only. "
                    "The comparison reuses the original H100 evaluation histories for development.",
        profiles=PROFILES, targets=RULES, comparisons=PAIRS, metrics=STATS)
    out = root/"reliability-analysis/object-plan.json"
    s = json.dumps(info,indent=2,sort_keys=True)+"\n"
    if out.exists() and out.read_text()!=s:
        raise ValueError("Changed study plan")
    if not out.exists():
        out.write_text(s)
    return sha(out)


def read(root, d, profile, evaluate):
    input_sets, output_sets = [],[]
    for t in ORIGINS:
        for seed in sorted(set(d["scene"])):
            ids = np.flatnonzero((d["task"]==t)&(d["scene"]==seed))
            stem = f"{t}-{seed}.npz"
            with np.load(root/"colors"/stem, allow_pickle=False) as f, np.load(
                    root/"audit"/stem,allow_pickle=False) as ref:
                for k,v in (("sampler",ref["seed"]), ("call",d["call"][ids]),
                            ("fields",FIELDS), ("profiles",PROFILES), ("times",TRACK_TIMES)):
                    np.testing.assert_array_equal(f[k],v)
                z,y = (f[k][:,:,profile,0].astype(float) for k in ("pred","obs"))
            input_sets.append((ids, y[:,0], z[:,HORIZONS], y[:,HORIZONS]))
            if evaluate:
                with np.load(root/"tapes"/stem, allow_pickle=False) as tape:
                    meta = json.loads(str(tape["info"]))
                    assert meta["passed"] and meta["split"] in ("pilot","eval")
                    assert meta["names"] == (["blue_peg","board"] if t==ORIGINS[0] else
                                              ["red_cube","green_block","blue_block"])
                    steps = tape["start"][d["call"][ids],None]+np.array((0,)+TIMES)
                    pts = tape["object_xyz"][steps]
                    colors = [0,0,0] if t==ORIGINS[0] else [0,1,2]
                    pts = pts[:,:,colors]
                    truth = project(pts)
                    disp = truth[:,1:]-truth[:,:1]
                    length = np.linalg.norm(pts[:,1:]-pts[:,:1],axis=-1)*1000.
                    include = np.broadcast_to(([0,0,1] if t==ORIGINS[0] else [1,1,1]), length.shape)
                    output_sets.append((ids, disp, length, include.astype(bool)))
    def array(rows):
        indices, *values = (np.concatenate(v) for v in zip(*rows, strict=True))
        order = np.argsort(indices)
        np.testing.assert_array_equal(indices[order], np.arange(len(d["task"])))
        return tuple(x[order] for x in values)
    return array(input_sets), array(output_sets) if evaluate else None


def change(start, later):
    if start.ndim != 3 or later.shape!=(len(start),3,3,8) or start.shape[1:]!=(3,8):
        raise ValueError("Align the three color estimates")
    ok = (start[:,None,:,0]>0.) & (later[...,0]>0.)
    result = (later[...,1:3]-start[:,None,:,1:3])*ok[...,None]
    return result,ok


def information(start, guess, inputs):
    n = len(start)
    def repeat(x):
        return np.broadcast_to(x[:,None],(n,3,x.shape[1]))
    def flatten(x):
        return x.swapaxes(1,2).reshape(n,3,-1)
    delta, ok = change(start, guess)
    state = np.concatenate([repeat(inputs["command"]), start], axis=2)
    visual = np.concatenate([state, flatten(guess), flatten(delta),
                             flatten(np.linalg.norm(delta,axis=-1)),flatten(ok)],axis=2)
    return dict(state=state, visual=visual,
                full=np.concatenate([visual,repeat(inputs["video"])],axis=2))


def observations(raw):
    start,pred,measured = raw
    delta, visible = change(start,pred)
    actual, tracked = change(start,measured)
    b = np.sum(delta**2,axis=-1)*tracked
    a = np.sum(delta*actual,axis=-1)*tracked
    return dict(delta=delta, visible=visible, tracked=tracked, actual=actual, a=a, b=b)


def regress(t, measurements, query, train, w):
    """Learn visual motion or one multiplicative correction from recorder images."""
    n = len(w)
    coef, direct = {}, {}
    for k in ("state","visual","full"):
        x = train[k].reshape(n*3,-1)
        z = query[k].reshape(len(query[k])*3,-1)
        for j in range(3):
            def apply(ok,target,weight):
                mask = ok.ravel()
                if mask.sum() < 20:
                    raise ValueError("Too few examples")
                model = algorithm(x[mask],target[ok],weight[ok])
                return model.predict(z).reshape(len(query[k]),3,*target.shape[2:])
            weights = np.broadcast_to(w[:,None], (n,3))
            if k in ("visual","state"):
                estimate = apply(measurements["tracked"][:,j], measurements["actual"][:,j], weights)
                direct.setdefault(k,[]).append(estimate)
            if k in ("visual","full"):
                b,a = measurements["b"][:,j], measurements["a"][:,j]
                fit = np.divide(a,b,out=np.zeros_like(a),where=b>0.)
                value = apply(b > 0.,fit,weights*b)
                coef.setdefault(k,[]).append(value.clip(0.,1.))
    out = {k:np.stack(v, axis=1) for k,v in coef.items()}
    for k,v in direct.items():
        out["direct_"+k] = np.stack(v,axis=1)*(t[:,None,:,0:1]>0.)
    return out


def revise(d, result, history, strength):
    """Use only previous movements to adjust estimated gain in this episode."""
    baseline = result["visual"]
    e = (history["a"]-history["b"]*baseline).sum(-1)
    energy = history["b"].sum(-1)
    if strength.shape != (3,) or not np.all(strength > 0.):
        raise ValueError("Nonpositive prior precision")
    estimate = {k:np.zeros_like(baseline) for k in ("first","online")}
    donor = np.zeros((len(set(d["scene"]))-1,)+baseline.shape)
    later = d["call"]>=FIRST
    for t in np.unique(d["task"]):
        labels = sorted(set(d["scene"]))
        for s in labels:
            ix = np.flatnonzero((d["scene"]==s)&(d["task"]==t))
            np.testing.assert_array_equal(d["call"][ix],np.arange(len(ix)))
            if len(ix)<=FIRST:
                raise ValueError("Need subsequent actions in each history")
            def increment(ids):
                return e[ids].sum(0)/(strength+energy[ids].sum(0))
            estimate["first"][ix[FIRST:]] = increment(ix[:FIRST])[None,:,None]
            for k,r in enumerate(ix):
                estimate["online"][r] = increment(ix[:k])[:,None]
            for j,other in enumerate(u for u in labels if u!=s):
                a = np.flatnonzero((d["scene"]==other)&(d["task"]==t)&~later)
                if len(a)!=FIRST:
                    raise ValueError("Require exactly three earlier movements")
                donor[j,ix[FIRST:]] = increment(a)[None,:,None]
    return [(baseline+x).clip(0.,1.) for x in (estimate["first"],donor,estimate["online"])]


def predictions(train, raw, study, test, pixel):
    info = information(*raw[:2],features(permitted(train)))
    x = information(*test[:2],features(permitted(study)))
    old, sample = observations(raw), observations(test)
    w = weights(train)
    result = regress(test[0], old, x, info, w)
    def weighted_mean(k):
        return (old[k].sum(-1)*w[:,None]).sum(0)
    energy = weighted_mean("b")
    static = ratio(weighted_mean("a"),energy)
    first, donor, online = revise(study,result,sample,SHRINK*energy)
    coeff = dict(stationary=np.zeros_like(pixel),praxis=np.ones_like(pixel),
                 pixel=pixel,switch=pixel>.5,object_fixed=np.broadcast_to(static,pixel.shape))
    out = {k:sample["delta"]*a[:,:,None,None] for k,a in coeff.items()}
    out.update(object=sample["delta"]*result["visual"][...,None],
               object_recent=sample["delta"]*first[...,None],
               object_donor=sample["delta"][None]*donor[...,None],
               object_online=sample["delta"]*online[...,None],
               object_full=sample["delta"]*result["full"][...,None],
               direct=result["direct_visual"],direct_no_video=result["direct_state"])
    if tuple(out)!=RULES or not all(np.isfinite(v).all() for v in out.values()):
        raise ValueError("Incomplete prediction")
    return out, sample["visible"], static


def assess(predicted, truth, visible):
    delta, length, present = truth
    if predicted.ndim == 4:
        predicted = predicted[None]
    if predicted.shape[1:] != delta.shape or delta.shape[:-1] != present.shape:
        raise ValueError("Unaligned physical movements")
    error = predicted-delta[None]
    distance = np.linalg.norm(error,axis=-1)
    changes = length>5.
    score = (distance,distance**2,np.abs(error[...,0]),np.abs(error[...,1]),
             changes[None]*distance, changes[None],visible[None],
             np.linalg.norm(predicted,axis=-1),np.linalg.norm(delta,axis=-1)[None])
    def reduce(x):
        return ((x.mean(0)*present).sum((1,2))/present.sum((1,2)))
    return {k:reduce(v) for k,v in zip(STATS,score,strict=True)}


def stats(d, estimates, truth, visible, later):
    keep = (d["call"]>=FIRST) if later else np.ones(len(d["call"]),bool)
    groups,w = group_matrix(d["task"][keep],d["scene"][keep],d["scene"][keep])
    metrics = {}
    for k,v in estimates.items():
        row = assess(v,truth,visible)
        metrics[k] = {name:score[keep] for name,score in row.items()}
    for a,b in PAIRS:
        metrics[a+"-"+b] = {k:z-metrics[b][k] for k,z in metrics[a].items()}
    return dict(groups=groups.tolist(),decisions=int(keep.sum()),metrics=summarize(metrics,w,True))


def run(root,phase):
    protocol=plan(root)
    print("Protocol",protocol,flush=True)
    if phase=="plan":
        return
    d = source(root)
    train, study = part(d,"train"),part(d,phase)
    where = root/"reliability-analysis"
    file = where/("adjust-"+phase+".npz")
    with np.load(file, allow_pickle=False) as f:
        for k in ("scene","task","call"):
            np.testing.assert_array_equal(f[k],study[k])
        pixel = f["combined"][:,:,0]
    for profile in range(len(PROFILES)):
        raw,_ = read(root,train,profile,False)
        test, truth = read(root,study,profile,True)
        pred,visible,static = predictions(train,raw,study,test,pixel)
        report = dict(spec=protocol,parent=sha(file),scales=static.tolist(),profile=profile)
        for tag, later in (("all",False), ("later",True)):
            report[tag] = stats(study,pred,truth,visible,later)
        for tag in ("all","later"):
            print(profile,tag,{k:round(v["euclidean"][0],3) for k,v in report[tag]["metrics"].items()
                               if k in RULES},flush=True)
        path = where/f"objects-{phase}-{profile}.json"
        path.write_text(json.dumps(report,indent=1,allow_nan=False)+"\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("phase",choices=("plan","pilot","eval"))
    a = ap.parse_args()
    run(a.root,a.phase)
