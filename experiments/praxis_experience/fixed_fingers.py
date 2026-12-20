"""Test the role of changing the grip in the goal-conditioned replay."""
from __future__ import annotations

from dataclasses import replace
import argparse
import json
from pathlib import Path
import numpy as np

import retarget as search
import retarget_trial as targets
import retarget_sim as simulator
import retarget_score as score
import reuse_trial as previous
from color_evidence import describe
from reliability_ranking import group_matrix, summarize
from loop_plan import sha

METHODS = ("repeat", "prior", "learned", "measured", "learned-no-video", "exact", "measured-gate")
FREE = ("prior","learned")
STOP = (.5, 1., 2.)


def plan(root):
    parent, _ = previous.plan(root)
    folder = root/"fixed-fingers"
    folder.mkdir(exist_ok=True)
    path = folder/"protocol.json"
    d = dict(parent=parent, methods=METHODS, limits=STOP,
        code={k:sha(Path(__file__).with_name(k)) for k in ("retarget_sim.py","fixed_fingers.py")},
        objective="Compare the learned feedback and the same optimizer without feedback when both "
                  "keep the original closure commands. Check whether the advantage changes when grip "
                  "is free. Evaluate three-dimensional error in addition to requested image positions.",
        interpretation="An earlier pilot showed a large error after releasing an object. Use the "
                       "six pilot decisions for diagnosis. Use all 96 decisions in the other tasks "
                       "for the separate test. Group the same-video pairs by task.",
        sensitivity="Keep the proposed command whenever the largest perceived discrepancy between "
                    "the requested and predicted object positions is at most 0.5, 1 or 2 pixels.")
    text = json.dumps(d,indent=2,sort_keys=True)+"\n"
    if not path.exists():
        path.write_text(text)
    if path.read_text()!=text:
        raise ValueError("Changed comparison")
    return sha(path), parent


def design(x, anchors, fits):
    """The planner receives a target and predictions for the original movement."""
    z, p, sizes = [], [], []
    for key in METHODS:
        request = replace(x, goal=(x.goal-anchors[key])*x.included[...,None])
        sizes.append(np.linalg.norm(request.goal,axis=-1).max(-1))
        if key=="repeat":
            value, pred = np.zeros((len(x.hand),4)), np.zeros_like(x.goal)
        else:
            value, pred = search.optimize(request,previous.effect_method(key),fits,close=False)
        z.append(value)
        p.append(pred)
    params = np.stack(z,axis=1)
    commands = search.commands(x.command, params)
    np.testing.assert_array_equal(commands[...,3:],np.broadcast_to(
        x.command[:,None,:,3:],commands[...,3:].shape))
    return dict(paths=commands,params=params,prediction=np.stack(p,axis=1),gap=np.stack(sizes,axis=1))


def original(root, phase, path, parent):
    origin = root/"cross"/path.name
    with np.load(path,allow_pickle=False) as f:
        record = dict(f)
    if str(record["spec"])!=parent or str(record["source"])!=sha(origin):
        raise ValueError("Unexpected earlier study")
    np.testing.assert_array_equal(record["methods"],previous.METHODS)
    np.testing.assert_array_equal(record["pair"],targets.PAIRED)
    return record, origin


def query(data, record):
    a = targets.SOURCE
    hand = np.column_stack([data["hand"][a,0], data["grip"][a,0]])
    start = np.repeat(describe(data["initial_camera"])[None],len(a),axis=0)
    video = np.stack([[describe(f) for f in v[:3]] for v in data["imagined"][a]])
    x = search.Request(hand,start,video,data["commands"][a,:15],record["destination"],record["included"])
    x.check()
    estimates = {k:record["baseline"][:,previous.METHODS.index(k)] for k in METHODS}
    return x, estimates


def prepare(root,phase,paths,spec,parent):
    weights, _, _ = targets.weights(root)
    folder = root/"fixed-fingers"/phase
    folder.mkdir(exist_ok=True)
    for path in paths:
        ref, origin = original(root,phase,path,parent)
        save = folder/path.name
        if save.exists():
            with np.load(save, allow_pickle=False) as f:
                if str(f["parent"])!=sha(path) or str(f["spec"])!=spec:
                    raise ValueError("Stale plan")
            continue
        with np.load(origin, allow_pickle=False) as f:
            x, anchors = query(f,ref)
        r = design(x,anchors,weights)
        for k in ("repeat","measured-gate"):
            np.testing.assert_array_equal(r["paths"][:,METHODS.index(k)],
                                          ref["paths"][:,previous.METHODS.index(k)])
        with save.open("xb") as out:
            np.savez_compressed(out, spec=spec, source=ref["source"], parent=sha(path), methods=METHODS,
                                pair=targets.PAIRED, included=x.included, goal=ref["goal"], **r)
        print(save.name,flush=True)


def results(root,phase,paths,spec,parent):
    stats, ids = [], []
    for path in paths:
        ref, origin = original(root,phase,path,parent)
        plan_file = root/"fixed-fingers"/phase/path.name
        with np.load(plan_file, allow_pickle=False) as f, np.load(origin,allow_pickle=False) as o:
            request = dict(f)
            src = {k:o[k] for k in ("commands","objects",*simulator.READ)}
        with np.load(root/("fixed-"+phase)/path.name,allow_pickle=False) as f, np.load(
                root/("tested-"+phase)/path.name,allow_pickle=False) as saved:
            a, b = dict(f), dict(saved)
        if str(request["spec"])!=spec or str(request["parent"])!=sha(path):
            raise ValueError("Incorrect new plan")
        for p, outcome, digest in ((path,b,parent),(plan_file,a,spec)):
            if (str(outcome["requested"])!=sha(p) or str(outcome["script"])!=sha(simulator.__file__) or
                    str(outcome["source"])!=sha(origin) or str(outcome["spec"])!=digest or not outcome["verified"]):
                raise ValueError("Replay mismatch")
        np.testing.assert_array_equal(a["methods"],METHODS)
        np.testing.assert_array_equal(a["pair"],targets.PAIRED)
        for k in ("task","scene","call"):
            np.testing.assert_array_equal(a[k],b[k])
        for k in ("repeat","measured-gate"):
            for f in simulator.READ:
                np.testing.assert_array_equal(a[f][:,METHODS.index(k)], b[f][:,previous.METHODS.index(k)])
        fixed = score.evaluate(src,request,a)
        free = score.evaluate(src,ref,b)
        out = {k:{f:v[:,j] for f,v in fixed.items()} for j,k in enumerate(METHODS)}
        for k in FREE:
            j = previous.METHODS.index(k)
            out[k+"-free"] = {f:v[:,j] for f,v in free.items()}
        for name in ("learned", "measured-gate"):
            for tol in STOP:
                accept = request["gap"][:,METHODS.index(name)]>tol
                out[name+"-"+str(tol)] = {k:np.where(accept,v,out["repeat"][k]) for k,v in out[name].items()}
        for j,k in (("learned","repeat"),("learned","prior"),("learned-free","prior-free"),
                    ("prior-free","prior"),("learned-free","learned"),("learned","measured-gate"),
                    ("learned","learned-no-video")):
            out[j+"__minus__"+k] = {f:v-out[k][f] for f,v in out[j].items()}
        A = out["learned-free__minus__prior-free"]
        B = out["learned__minus__prior"]
        out["interaction"] = {k:v-B[k] for k,v in A.items()}
        stats.append(out)
        ids.append([a[k].item() for k in ("task","scene","call","job")])
    t,s,c,j=map(np.array,zip(*ids,strict=True))
    if phase=="held" and set(zip(t,s,c,strict=True))!={(a,b,d) for a in targets.NEW_TASKS
                 for b in simulator.native.SEEDS for d in simulator.native.CALLS}:
        raise ValueError("Incomplete held-out analysis")
    units,w=group_matrix(t,s,t)
    result={}
    for i,label in enumerate(score.SOURCES):
        r={k:{f:np.array([row[k][f][2*i:2*i+2].mean() for row in stats]) for f in stats[0][k]} for k in stats[0]}
        result[label]=summarize(r,w,phase=="held")
        print(label,[(k,round(v["physical"][0],3)) for k,v in result[label].items()])
    dest=root/"fixed-fingers"/(phase+"-"+str(len(t))+".json")
    meta=dict(protocol=spec,task=units.tolist(),jobs=np.unique(j).tolist(),results=result)
    dest.write_text(json.dumps(meta,indent=1,allow_nan=False)+"\n")


def run(root, phase, evaluate):
    spec, parent = plan(root)
    if phase=="plan":
        return
    paths=sorted((root/"reuse"/phase).glob("*.npz"))
    if not paths or (phase=="held" and len(paths)!=96):
        raise ValueError("Missing goal examples")
    (results if evaluate else prepare)(root,phase,paths,spec,parent)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("phase",choices=("plan","source","held"))
    ap.add_argument("--evaluate",action="store_true")
    a=ap.parse_args()
    run(a.root,a.phase,a.evaluate)
