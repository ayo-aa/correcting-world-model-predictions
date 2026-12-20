"""Obtain paired observations and pose measurements at the six-step horizon.

This module checks camera, hand and source identities before triangulating.
Each learner receives a single outcome for the command assigned at its state.
The evaluator can read the simulator trajectories for an independent audit.
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np

import midpoint_data as data
from sensor_geometry import position, fingers
from reliability_transfer import concatenate
from loop_plan import sha
from image_tracks import project

TIMES = (0,3,9)


def locate(h,t):
    if h.ndim!=3 or h.shape[2]!=8 or t.shape!=(*h.shape[:2],2,3,8):
        raise ValueError("Require two views and a measured pose per camera exposure")
    return position(np.broadcast_to(h[:,:,None],(*h.shape[:2],3,8)),
                    t.transpose(0,1,3,2,4))


def motion(h,t):
    z = locate(h,t)
    valid = z["valid"][:,1:]&z["valid"][:,:1]
    delta = (z["point"][:,1:]-z["point"][:,:1])*1000.
    return dict(change=np.where(valid[...,None],delta,0.),valid=valid,
                first=z["valid"][:,0],initial=z["point"][:,0],
                gap=np.maximum(z["gap"][:,1:],z["gap"][:,:1]))


def read(root,name,profile,expected):
    w = root/"wrist"/name
    c = root/"midpoint"/name
    ref = root/"continuation-archive"/name
    with np.load(w,allow_pickle=False) as a,np.load(c,allow_pickle=False) as b:
        if (str(a["reference"])!=sha(ref) or str(b["reference"])!=sha(ref)
            or str(a["code"])!=sha(Path(__file__).with_name("wrist_pose.py"))
            or str(a["calibration"])!=sha(Path(__file__).with_name("sensor_geometry.py"))
            or str(a["protocol"])!=expected or str(b["protocol"])!=expected
            or np.max(a["difference"])>=1.e-6 or not np.isfinite(a["difference"]).all()):
            raise ValueError("Wrist measurement has a different origin or calibration")
        for i in ("call","tick"):
            np.testing.assert_array_equal(a[i],b[i])
        h = a["hand"]
        np.testing.assert_array_equal(h[:,1:,[0,1,2,7]],b["reached"])
        c = b["camera"][:,:,profile].astype(float)
        if c.shape!=(len(h),26,2,3,8) or profile not in (0,1):
            raise ValueError("Incomplete set of exposures")
        return dict(**motion(h,c),difference=a["difference"],
                    call=a["call"],hand=h[:,0],job=np.repeat(str(a["job"]),len(h)))


def outcomes(root,d,x,profile=0):
    spec,_ = data.protocol(root/"midpoint")
    batch = []
    calibration = []
    keys = []
    for path in data.files(root,"train")[1]:
        z = read(root,path.name,profile,spec)
        task,scene = path.stem.split("-")
        keys.extend((task,int(scene),k) for k in z.pop("call"))
        calibration.append(z.pop("difference"))
        batch.append(z)
    if len(keys)!=1020 or keys!=list(zip(d["task"],d["scene"],d["call"],strict=True)):
        raise ValueError("Unordered or missing training outcomes")
    both = concatenate(batch)
    np.testing.assert_array_equal(both.pop("hand"),x["hand"][:,-1])
    return both,np.max(calibration,axis=0)


def requests(root,phase,d,x,proposals):
    """Recreate the commanded fingertip paths without opening any scoring arrays."""
    kind,paths = data.files(root,phase)
    commands,index = [],0
    for p in paths:
        with np.load(p,allow_pickle=False) as f:
            if kind=="archive":
                use = np.flatnonzero(f["length"]>=data.END)
                rows = f["start"][use,None]+np.arange(data.END)
                cmd = np.column_stack([f["pose"],f["grip"]])[rows]
            else:
                cmd = f["commands"][:4,:data.END]
                use = np.repeat(int(p.stem.split("-")[2]),4)
            stop = index+len(cmd)
            task,scene,*_ = p.stem.split("-")
            np.testing.assert_array_equal(d["call"][index:stop],use)
            np.testing.assert_array_equal(d["task"][index:stop],task)
            np.testing.assert_array_equal(d["scene"][index:stop],int(scene))
            commands.append(cmd)
            index = stop
    full = np.concatenate(commands)
    if len(full)!=len(d["task"]):
        raise ValueError("Incomplete command history")
    history = full[:,:9].astype(float)
    past = history[:,:,:3]+data.PINCH*history[:,:,[5,8,11]]
    np.testing.assert_allclose(project(past),x["intended"],atol=1.e-10)
    np.testing.assert_array_equal(x["sent"],history[:,:,12])
    paths = {"past":past[:,None,3:]}
    for name,q in proposals.items():
        with patch.object(data,"project",lambda a:a):
            target = data.actions(full,name)
        np.testing.assert_allclose(project(target["tip"]),q["tip"],atol=1.e-10)
        np.testing.assert_array_equal(target["grip"],q["grip"])
        paths[name] = target["tip"]
    return paths


def observe(x):
    hand = x["hand"][:,TIMES]
    loc = locate(hand,x["seen"])
    z = fingers(hand)
    np.testing.assert_allclose(project(z),x["past"][:,TIMES],atol=1.e-7)
    return dict(**loc,tip=z)
