"""Prepare independent blind command generation tests for source and held tasks.

The evaluator supplies a desired change in projected object position relative
to the first attempt. A hidden native action establishes reachability. Only
the planner's reference commands and imagined video enter optimization.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import numpy as np

from color_evidence import describe
from cross_score import PAIRS, plan as original
from loop_plan import ORIGINS, NEW_TASKS, sha
import practice_trial as practice
from reliability_contrast import endpoints, branch
import retarget as model

PAIRED=PAIRS["action"]+PAIRS["video"]
SOURCE=np.array([s for s,t in PAIRED])
TARGET=np.array([t for s,t in PAIRED])
STEPS=(3,9,15)
PROFILE=0
DRAWS=30000
CONTROL=("repeat","gate","hand","hand-transfer","video-random","video-unrelated",
         "video-endpoints","video-routine","video-handselected","hand-videoselected",
         "reverse","camera","no-grip")
PRINCIPAL="video-transfer"
PAIRED_TESTS=tuple((PRINCIPAL,k) for k in CONTROL)+(
        ("video-random","hand-random"),("video-random","video-endpoints"),
        ("video-handselected","hand-transfer"),("hand-videoselected","hand-transfer"),
        ("hand-transfer","gate"),("hand-transfer","repeat"),("gate","repeat"))


def weights(root):
    code=practice.protocol(root)
    path=root/f"practice-results/practice-{PROFILE}.npz"
    with np.load(path,allow_pickle=False) as f:
        if str(f["spec"])!=code or not set(f["task"])==set(ORIGINS) or len(f["scene"])!=1021:
            raise ValueError("Expect the earlier camera-only practice predictors")
        np.testing.assert_array_equal(f["seeds"],practice.SEEDS)
        if set(f["scene"])!=set(range(2100,2132)):
            raise ValueError("Practice must use earlier episodes")
        fits={k:f[k+"-510"].mean(0) for k in model.LEARNED}
    return fits,sha(path),code


def plan(root):
    fits,identity,parent=weights(root)
    folder=root/"retarget"
    folder.mkdir(exist_ok=True)
    path=folder/"protocol.json"
    code={k:sha(Path(__file__).with_name(k)) for k in
          ("retarget.py","retarget_trial.py","retarget_sim.py","retarget_score.py")}
    cfg=dict(code=code,model=identity,fit=parent,paired=PAIRED,primary=PRINCIPAL,methods=model.METHODS,
        tests=PAIRED_TESTS,profile=PROFILE,draws=DRAWS,trust=model.PENALTY,iterations=model.ROUNDS,
        width=model.DELTA,limit=model.SCALE,closure=model.GRIP,sampling=original(root/"cross-audit"),
        question="Can a model generate a new movement that brings the objects closer to a reachable "
                 "goal? Supply a request for a shift relative to a first attempt. A separate native "
                 "command is known only to the evaluator. Require exact Linux replay of the prefix, "
                 "all preexisting native movements and the unmodified reference.",
        learning="Average eight independently fitted coefficient vectors per method. Give each the "
                 "same numerical optimizer. The movement may alter only the destination and finger "
                 "closure. The video stays fixed. No simulation access during search.",
        objective="The requested shift is the physical difference between achieved object centers "
                  "projected into the exterior image after 15 commands. Include every named color in "
                  "the color mapping. A separate variant reads only the visible color regions at that "
                  "time from the two camera images. Score both with the same physical evaluator.",
        primary_result="Mean Euclidean image distance from the hidden command per included object at "
                  "step 15. Average the two pairs sharing a video, both calls and three layouts per "
                  "held task. Compare the learned video model to repeating the movement, a proximity "
                  "gate, and the geometry model, in that order. Report all 16 held task means.",
        other="Check distance in physical space, comparably generated commands after reversing the "
              "goal, observations used in practice, changing video noise, and fractions improving or "
              "losing over 0.25 pixels. Keep all cases with or without an initial difference.",
        limitations="The relative request uses simulator-generated goals. The planner can use all "
                    "specified colors, even when occluded. This measures local redirection with "
                    "resets. The rest of the episode remains outside this test.")
    text=json.dumps(cfg,indent=2,sort_keys=True)+"\n"
    if not path.exists():
        path.write_text(text)
    if path.read_text()!=text:
        raise ValueError("Changed goal study")
    return sha(path),fits,cfg["sampling"]


def requests(data):
    """Construct requests in the evaluator and separate teacher-side information."""
    screen,xyz,include=endpoints(data["positions"],data["objects"])
    anchor=SOURCE
    delta=(screen[TARGET,-1]-screen[anchor,-1])*include[None,:,None]
    state=describe(data["initial_camera"])
    video=np.stack([[describe(a) for a in rows[:3]] for rows in data["imagined"][anchor]])
    hand=np.column_stack([data["hand"][anchor,0],data["grip"][anchor,0]])
    mask=np.broadcast_to(include,(len(anchor),3)).copy()
    x=model.Request(hand,np.repeat(state[None],len(anchor),axis=0),video,data["commands"][anchor,:15],
                    delta,mask)
    x.check()
    actual=np.stack([describe(a[4])[PROFILE,0] for a in data["observed"]])
    ok=(actual[anchor,:,0]>0)&(actual[TARGET,:,0]>0)&mask
    request=(actual[TARGET,:,1:3].astype(float)-actual[anchor,:,1:3])*ok[...,None]
    camera=replace(x,goal=request,included=ok)
    camera.check()
    return x,camera


def solve(x,camera,fits):
    """Reference-only geometry and learned optimization share a trust region."""
    params=[]
    expected=[]
    for method in model.METHODS:
        if method=="repeat":
            z=np.zeros((len(x.goal),4))
            y=np.zeros_like(x.goal)
        else:
            forecast=method if method in model.LEARNED+("gate","hand") else PRINCIPAL
            query=camera if method=="camera" else x
            if method=="reverse":
                query=replace(x,goal=-x.goal)
            z,y=model.optimize(query,forecast,fits,PROFILE,method!="no-grip")
        params.append(z)
        expected.append(y)
    values=np.stack(params,axis=1)
    paths=model.commands(x.command,values)
    np.testing.assert_array_equal(paths[:,0],x.command)
    np.testing.assert_array_equal(paths[:,:,0],np.broadcast_to(x.command[:,None,0],paths[:,:,0].shape))
    return dict(params=values,paths=paths,prediction=np.stack(expected,axis=1))


def run(root,phase):
    spec,fits,protocol=plan(root)
    print("Command generation",spec,flush=True)
    if phase=="plan":
        return
    output=root/"retarget"/phase
    output.mkdir(exist_ok=True)
    tasks=ORIGINS if phase=="source" else NEW_TASKS
    files=[p for p in sorted((root/"cross").glob("*.npz")) if p.name.split("-")[0] in tasks]
    if not files or (phase=="held" and (len(files)!=96 or len(list((root/"cross").glob("*.npz")))!=108)):
        raise ValueError("Expect complete transfer data or source episodes")
    for j,f in enumerate(files):
        path=output/f.name
        identity=sha(f)
        if path.exists():
            with np.load(path,allow_pickle=False) as z:
                if str(z["spec"])!=spec or str(z["source"])!=identity:
                    raise ValueError("Changed reference")
            continue
        branch(f,root/"cross-audit",protocol)
        with np.load(f,allow_pickle=False) as data:
            x,camera=requests(data)
        result=solve(x,camera,fits)
        with path.open("xb") as h:
            np.savez_compressed(h,spec=spec,source=identity,pair=PAIRED,methods=model.METHODS,
                camera=camera.goal,visible=camera.included,goal=x.goal,included=x.included,**result)
        print(j+1,f.name,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("phase",choices=("plan","source","held"))
    args=ap.parse_args()
    run(args.root,args.phase)
