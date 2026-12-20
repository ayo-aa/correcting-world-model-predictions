"""Render two paired continuations for explanation after scoring.

Replay the original H100 actions through the branch point. For each
counterfactual, check object positions and gripper closure at every step
against the headless CPU run before retaining the rendered sensor views.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
import numpy as np

from arm_branches import verify_frame
from continuation_views import observe
from gentle_motion import schedule,freeze
from local_branches import snap,restore
from partial_execution import CUT,H,SETTINGS_SHA,sha
from praxis_factorial import digest
from response_views import tile
from software_views import prepare,simulation


def render(env,renderer,test,tape,call,axis,read=observe,convert=tile):
    eq=np.testing.assert_array_equal
    if not 0<=axis<6:
        raise ValueError("Choose a signed arm direction numbered 0 through 5")
    body=[env.model.body(k).id for k in test["objects"]]
    env.reset(int(test["scene"]))
    ii,=np.flatnonzero(test["call"]==call)
    tick=int(tape["start"][call])+CUT
    assert env.prompt==str(tape["prompt"]) and tick==test["tick"][ii]
    verify_frame(env,tape,0,body)
    for t in range(tick):
        env.step(tape["pose"][t],float(tape["grip"][t]))
        verify_frame(env,tape,t+1,body)
    snapshot=snap(env)
    assert digest(snapshot[0])==test["initial"][ii]
    command=np.column_stack((tape["pose"][tick:tick+H],tape["grip"][tick:tick+H]))
    arm,grip=schedule(command)
    indices=np.array([7+axis,13+axis])
    eq(arm[indices[0]],arm[indices[1]])
    # Restoration refreshes derived positions at the next integration step.
    # Capture the common initial state while all kinematics are current.
    start=read(env,renderer)
    for a in indices:
        eq(env.data.xpos[body],test["positions"][ii,a,0])
    stream=[]
    for a in indices:
        restore(env,snapshot)
        stream.append(start)
        for k in range(H):
            obs=env.step(arm[a,k],float(grip[a,k]))
            eq(env.data.xpos[body],test["positions"][ii,a,k+1])
            eq(np.r_[obs.ee_pose[:3].astype(float),np.float64(obs.grip)],test["outcome"][ii,a,k])
            assert obs.status.failed==test["events"][ii,a,k+1,0]
            stream.append(read(env,renderer))
    frames=np.stack([convert(rows) for rows in zip(*stream,strict=True)],axis=1)
    frames=frames.reshape(2,1+H,*frames.shape[1:])
    eq(frames[0,0],frames[1,0])
    return dict(call=call,tick=tick,axis=axis,arm=arm[indices],grip=grip[indices],
                rows=indices,views=frames)


def run(root,dest,cases):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    path=root/"runs/option-b-capture-v2/settings.json"
    assert sha(path)==SETTINGS_SHA
    cfg=json.loads(path.read_text())["config"]
    spec,_=freeze(dest/"reference")
    for case in cases:
        key,scene,call,axis=case.split("-")
        name=key+"-"+scene+".npz"
        source=root/"runs/experience-tapes-v1"/name
        ref=root/"runs/experience-small-v1/archive"/name
        out=dest/(case+".npz")
        if out.exists() or shutil.disk_usage(dest).free<2*1024**3:
            raise FileExistsError("Check output availability")
        with np.load(source,allow_pickle=False) as f,np.load(ref,allow_pickle=False) as g:
            tape,test=dict(f),dict(g)
        assert str(test["source"])==sha(source) and str(test["protocol"])==spec
        assert bool(test["verified"]) and key==str(test["task"]) and int(scene)==int(test["scene"])
        with simulation(cfg,key) as env:
            renderer=env.cameras
            env.cameras=None
            try:
                frames=render(env,renderer,test,tape,int(call),int(axis))
            finally:
                env.cameras=renderer
        tmp=out.with_suffix(".partial")
        with tmp.open("xb") as stream:
            np.savez_compressed(stream,**frames,source=sha(source),reference=sha(ref),
                code=sha(__file__),spec=spec,job=os.environ["SLURM_JOB_ID"],case=case)
        tmp.replace(out)
        print(case,frames["views"].shape,sha(out),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("dest",type=Path)
    parser.add_argument("cases",nargs="+")
    a=parser.parse_args()
    if os.environ.get("SLURM_JOB_GPUS") or int(os.environ["SLURM_CPUS_PER_TASK"])<2:
        raise ValueError("Require CPU software rendering")
    with tempfile.TemporaryDirectory(prefix="grip-views-",dir="/tmp") as cache:
        prepare(Path(cache),min(4,int(os.environ["SLURM_CPUS_PER_TASK"])))
        run(a.root,a.dest,a.cases)
