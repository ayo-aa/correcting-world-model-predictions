"""One interaction per restored decision, with two action responses held out.

The intervention is a scalar gain on a recorded 18-row command tape. Each
copy starts in exactly the same state. The true coordinates of every object
are used only to construct a simulated position sensor and the test targets.
Image-plane sensor observations are privileged, quantized projections of
these coordinates. They are not learned estimates from newly rendered frames.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np

from benefit import reduce_objects
from grip_replay import WORLDS,FIT,ALPHA
from grip_transfer import TEST,TASKS
from image_tracks import read_colors,project
from local_effects import load_data,load_targets,sensors
from surface_analysis import sha

PROBES=(0,2,4)
QUERY=(1,3)
DEFAULT=2
H=12
DEADBAND=5.
TRAIN=np.arange(len(FIT))
SEED=398318
CHANNELS=("history","video","error","proprio","privileged")
STUDIES=("other","same","pooled")


def aggregate(v,mask):
    # The ordering of blocks and the number of valid rows vary by task.
    return reduce_objects(v,mask)


def get_readings(p,folder,h):
    records=[]
    for meta in p.meta:
        with np.load(folder/(meta["name"]+".npz"),allow_pickle=False) as d:
            records.append(d["sensor"][:,:,:,p.index(h)])
    return np.concatenate(records).astype(float)


def image_measurement(p,positions,mask):
    # Supply only relative camera movement, rounded to the nearest whole
    # pixel at both ends. Keep every named marker even through occlusion.
    mapping=np.where((p.task==TASKS[0])[:,None],0,np.arange(3)[None])
    initial=p["object0"][np.arange(len(mapping))[:,None],mapping].astype(float)
    xyz=initial[:,None,None]+positions*.001
    first=np.rint(project(initial))
    last=np.rint(project(xyz))
    return (last-first[:,None,None])*mask[:,None,None,:,None]


def prepare(root,h=H):
    p=load_data(root/"audit")
    positions,mask,_,_=load_targets(p,root/"local",h)
    measured=get_readings(p,root/"local",h)
    obs,dream=read_colors(p,root/"colors")
    base,_,_,_,_,_,x=sensors(p,h,obs,dream,0)
    projected=image_measurement(p,positions,mask)
    raw=p["commands"][:,:h]
    prefix=np.column_stack((p["hand0"],raw[:,:,-1],raw[:,[0,-1],:3].reshape(len(raw),-1),
        np.diff(raw[:,:,:3],axis=1).max(1),np.diff(raw[:,:,:3],axis=1).min(1)))
    geometry={k:np.column_stack((prefix,aggregate(x[k],mask))) for k in ("history","video")}
    magnitude=np.linalg.norm(positions,axis=-1).max(-1)
    lo,hi=QUERY
    response=magnitude[:,:,hi]-magnitude[:,:,lo]
    # The state reader excludes the two action queries in this study.
    return SimpleNamespace(p=p,position=positions[:,:,PROBES],measured=measured[:,:,PROBES],
             obs=projected[:,:,PROBES],mask=mask,base=base,geometry=geometry,
             target=response,h=h)


def features(table,rows,world,probe,channel):
    """The only interaction input is the outcome for this single selected probe."""
    channel_uses_video=channel in ("video","error")
    key="video" if channel_uses_video else "history"
    inputs=table.geometry[key][rows]
    if probe is None:return inputs
    j=PROBES.index(probe)
    assert len(rows)==len(world) and channel in CHANNELS
    seq=rows,world,j
    arm=table.measured[seq]
    if channel=="proprio":return np.column_stack([inputs,arm])
    mask=table.mask[rows]
    xy=table.obs[seq]
    data=[inputs,arm,aggregate(xy,mask),np.max(np.linalg.norm(xy,axis=-1),axis=-1)]
    if channel=="privileged":
        xyz=table.position[seq]
        data.extend([aggregate(xyz,mask),np.linalg.norm(xyz,axis=-1).max(-1)])
    if channel=="error":
        # A matched prediction error is defined only for the original proposal.
        if probe!=DEFAULT:raise ValueError("The archived video predicts the default action")
        diff=xy-table.base[rows]
        data.extend([aggregate(diff,mask),np.linalg.norm(diff,axis=-1).max(-1)])
    out=np.column_stack(data)
    if not np.isfinite(out).all():raise ValueError("Invalid predictor input")
    return out


def protocol(root,folder):
    assert not set(PROBES)&set(QUERY) and tuple(np.array(ALPHA)[list(QUERY)])==(.9,1.1)
    p=load_data(root/"audit")
    eligible=p.split=="eval"
    train=p.split=="train"
    assert len(np.unique(p.group[eligible]))==16
    assert len(np.unique(p.group[train]))==64
    assert not set(p.seed[train])&set(p.seed[eligible])
    assert not set(TRAIN)&set(TEST)
    folder.mkdir(exist_ok=False,parents=True)
    report=dict(h=H,secondary_times=[3,6,18],probes=[ALPHA[k] for k in PROBES],
       queries=[ALPHA[k] for k in QUERY],default=ALPHA[DEFAULT],known=FIT,
       held_out=[WORLDS[j] for j in TEST],seed=SEED,task_scopes=STUDIES,
       calibration_input="One actual sensor response from the same fully restored state",
       measured="hand position, gripper closure and ideal projected centers quantized to pixels",
       target="difference in largest object displacement, 110% minus 90% grip strength, in mm",
       decision="Select the maximum and minimum motion alternatives on independent resets",
       regret="average distance lost relative to the optimum for both opposing goals. A tie splits the loss equally.",
       primary_scope="other",primary_probe=DEFAULT,primary="regret",
       comparisons=["history after vs before","video after vs before","video minus history after",
                    "error minus video","video minus stronger closure gives greater displacement"],
       sensitivity_mm=DEADBAND,initial_features="geometry, commands and previously observed motion",
       evaluable=int(eligible.sum())*len(TEST),training="exclude pilot scenes, all evaluation scenes and four unseen dynamics",
       validation="individual case predictions sealed before rankings, paired scene bootstrap",
       exploratory="Study designed after prior full-action evaluation on these same scenes.",
       source=sha(__file__))
    (folder/"protocol.json").write_text(json.dumps(report,allow_nan=False,indent=2)+"\n")
    print("Protocol",sha(folder/"protocol.json"))


if __name__=="__main__":
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("root",type=Path)
    q.add_argument("folder",type=Path)
    a=q.parse_args()
    protocol(a.root,a.folder)
