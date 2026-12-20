"""Test correction after an attempt, for prediction and generation independently.

In one test the model receives a different command and forecasts its result.
In the other, the model receives only a requested final displacement relative
to the starting image. Its planner must generate a command. A teacher produces
reachable requests and remains inaccessible to the planner.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import numpy as np

from color_evidence import describe
from reliability_contrast import branch, endpoints
from reliability_contents import inputs, permitted
from loop_plan import sha
import retarget as search
import retarget_trial as old
import reuse_error as learner

PRIMARY="learned"
CONTROLS=("prior","measured","global","borrowed","opposite","measured-gate","prior-gate",
          "learned-no-video","learned-random","exact","raw-video","copy","learned-raw")
METHODS=("repeat",PRIMARY)+CONTROLS
TESTS=tuple((PRIMARY,k) for k in ("repeat",*CONTROLS))+(
    ("measured","prior"),("global","prior"),("measured-gate","prior-gate"),
    ("learned-no-video","prior"),("measured","measured-gate"),("exact","prior"),
    ("learned-raw","raw-video"),("learned-raw","prior"))


def plan(root):
    first,_,sampling=old.plan(root)
    out=root/"reuse"
    out.mkdir(exist_ok=True)
    path=out/"protocol.json"
    body=dict(parent=first,sampling=sampling,methods=METHODS,pairs=old.PAIRED,tests=TESTS,
        code={k:sha(Path(__file__).with_name(k)) for k in
            ("reuse_error.py","reuse_trial.py","reuse_score.py","retarget_sim.py",
             "reliability_contents.py","reliability_scale.py","reliability_transfer.py")},
        fit=dict(folds=learner.FOLDS,trees=learner.TREES,seed=learner.SEED),
        goal="Specify the displacement of each named object's projected center from its original "
             "location after 15 commands. The request comes from another achievable action and "
             "leaves the response of the original attempt unknown. No current attempt is required "
             "for the prior, prior-gate or raw-video controls. Other deployable variants may make "
             "one attempt, observe a camera image and repeat from the original position.",
        prediction="Evaluate forecasting a supplied new action separately. The geometry predictor "
                   "estimates a prior for the initial action. Use the earlier video-conditioned "
                   "change predictor to extrapolate from that prior. Compare predictions with a "
                   "learned or fixed correction from measured motion in the initial attempt. A "
                   "second comparison uses the color trajectory in the imagined video as the prior.",
        learning="Each earlier starting position contributes an original and a random changed action "
                 "for estimating the feedback multiplier. Predict both with other training layouts. "
                 "Learn fractional carryover from measured camera residuals on the paired trials. "
                 "Use the same previously frozen effect models for every test condition.",
        controls="Apply the same reliability multiplier to a residual retrieved from an earlier "
                 "training situation with similar geometry. Check the opposite sign, zero change "
                 "forecast, direct physical rule and omission of video. Exact attempt displacements "
                 "enter a privileged control only. The old source data informed this extension.",
        primary="In same-video comparisons, first test whether learned feedback reduces mean distance "
                "in pixels for a supplied new command. Then test the actual generated movement using "
                "the same comparison. Compare with using all measured displacement and with the "
                "simple gate. Inspect physical error in millimeters. Keep other video draws separate.",
        inference="Use 30,000 paired draws of the 16 other tasks. Report all source results as pilots.")
    text=json.dumps(body,indent=2,sort_keys=True)+"\n"
    if not path.exists():
        path.write_text(text)
    if path.read_text()!=text:
        raise ValueError("New feedback specification")
    return sha(path),sampling


def inputs_for_request(data,proposals,model):
    """Build the fresh memory for each individual reference movement."""
    idx=old.SOURCE
    start=describe(data["initial_camera"])
    now=np.repeat(start[None],len(idx),axis=0)
    initial=now[:,0,0].astype(float)
    image=np.stack([[describe(frame) for frame in v[:3]] for v in data["imagined"][idx]])
    guess=image[:,:,0,0].astype(float)
    command=data["commands"][idx,:15]
    observed=np.stack([describe(v[4])[0,0] for v in data["observed"][idx]]).astype(float)
    own={k:v[idx] for k,v in permitted(proposals).items()}
    geom=inputs(own,initial,guess)["geometry"]
    anchors,reading=model.predict(geom,initial,observed,own["palm"])
    raw,seen=learner.reading(initial,guess[:,-1])
    anchors["raw-video"]=raw
    anchors["learned-raw"]=raw+reading["gain"][...,None]*(reading["observed"]-raw)*reading["valid"][...,None]
    anchors["copy"]=anchors["measured"]
    anchors["repeat"]=anchors["prior"]
    anchors["prior-gate"]=anchors["prior"]
    anchors["measured-gate"]=anchors["measured"]
    anchors["learned-no-video"]=anchors["learned"]
    anchors["learned-random"]=anchors["learned"]
    blank=search.Request(own["palm"],now,image,command,np.zeros_like(raw),np.ones_like(seen))
    blank.check()
    return blank,anchors,reading


def effect_method(k):
    if k in ("repeat","copy"):
        return None
    if k in ("prior-gate","measured-gate"):
        return "gate"
    return {"learned-no-video":"hand-transfer","learned-random":"video-random"}.get(k,old.PRINCIPAL)


def generate(x,anchor,fits,method):
    """Generate a path with only the requested final displacement and given forecast."""
    engine=effect_method(method)
    if engine is None:
        return np.zeros((len(x.goal),4)),np.zeros_like(x.goal)
    query=replace(x,goal=(x.goal-anchor)*x.included[...,None])
    return search.optimize(query,engine,fits)


def new_action(x,alternative,fits):
    """Forecast a supplied command. No information about its result is used."""
    from practice_effect import encode
    inputs=dict(commands=np.stack([x.command,alternative],axis=1),now=x.now,
                video=x.video,hand=x.hand)
    features={v:encode(inputs,0,v) for v in search.VIEW}
    result={None:np.zeros_like(x.goal)}
    for method in ("gate","hand-transfer","video-transfer","video-random"):
        data=features[method.split("-")[0] if method!="gate" else "hand"]
        if method=="gate":
            y=data["gate"][:,:,-1]
        else:
            y=np.einsum("nmcdp,p->nmcd",data["x"][:,:,-1],fits[method])
        result[method]=y[:,1]-y[:,0]
    return result


def products(data,context,predictor,fits):
    """Complete the prediction test before revealing the separate requested goal."""
    empty,anchor,reading=inputs_for_request(data,context,predictor)
    later=data["commands"][old.TARGET,:15]
    deltas=new_action(empty,later,fits)
    proposals={k:position+deltas[effect_method(k)] for k,position in anchor.items()}
    # Only the evaluator knows both outcomes. Exact is a privileged instrument check.
    truth,_,included=endpoints(data["positions"],data["objects"])
    target=truth[old.TARGET,-1]
    reference=truth[old.SOURCE,-1]
    mask=np.broadcast_to(included,(len(target),3))
    anchor["exact"]=reference
    proposals["exact"]=reference+deltas[effect_method("exact")]
    x=replace(empty,goal=target*mask[...,None],included=mask)
    generated=[generate(x,anchor[k],fits,k) for k in METHODS]
    z=np.stack([r[0] for r in generated],axis=1)
    pred=np.stack([r[1] for r in generated],axis=1)
    paths=search.commands(empty.command,z)
    np.testing.assert_array_equal(paths[:,0],empty.command)
    return dict(paths=paths,params=z,prediction=pred,included=mask,goal=(target-reference)*mask[...,None],
        destination=x.goal,estimated=np.stack([proposals[k] for k in METHODS],axis=1),
        baseline=np.stack([anchor[k] for k in METHODS],axis=1),**reading)


def run(root,phase):
    spec,protocol=plan(root)
    print("Feedback protocol",spec,flush=True)
    if phase=="plan":
        return
    predictor,info=learner.train(root)
    print("Training",info,flush=True)
    fits,*_=old.weights(root)
    out=root/"reuse"/phase
    out.mkdir(exist_ok=True)
    tasks=old.ORIGINS if phase=="source" else old.NEW_TASKS
    paths=[p for p in sorted((root/"retarget"/phase).glob("*.npz")) if p.name.split("-")[0] in tasks]
    if not paths or (phase=="held" and len(paths)!=96):
        raise ValueError("Require earlier plans and a complete transfer cohort")
    for j,path in enumerate(paths):
        src=root/"cross"/path.name
        output=out/path.name
        if output.exists():
            with np.load(output,allow_pickle=False) as f:
                if str(f["source"])!=sha(src) or str(f["spec"])!=spec or str(f["parent"])!=sha(path):
                    raise ValueError("Inconsistent records")
            continue
        context=branch(src,root/"cross-audit",protocol)
        with np.load(src,allow_pickle=False) as data:
            result=products(data,context,predictor,fits)
        with np.load(path,allow_pickle=False) as before:
            np.testing.assert_array_equal(before["included"],result["included"])
            np.testing.assert_array_equal(before["goal"],result["goal"])
            np.testing.assert_array_equal(before["paths"][:,search.METHODS.index(old.PRINCIPAL)],
                                          result["paths"][:,METHODS.index("exact")])
        with output.open("xb") as f:
            np.savez_compressed(f,source=sha(src),parent=sha(path),spec=spec,training=json.dumps(info),
                methods=METHODS,pair=old.PAIRED,**result)
        print(j+1,path.name,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("phase",choices=("plan","source","held"))
    a=p.parse_args()
    run(a.root,a.phase)
