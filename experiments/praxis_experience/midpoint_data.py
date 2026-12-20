"""Assemble observations at the decision boundary and seal later labels.

The side of the camera facing the scene supplies two coordinates per color.
A command is a full pose and closure request. The prediction code receives
only six future commands for each option and the observations through step nine.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

from color_evidence import TRACK_TIMES, describe, PROFILES
from continuation_data import IMAGES, IMAGINED
from cross_score import plan as sampling
from gentle_data import recorded_spec, CLUSTER_RAMP
import gentle_motion as small
from image_tracks import project
from loop_plan import NEW_TASKS, ORIGINS
from midpoint_sensors import AHEAD, protocol
from partial_execution import CUT, END, GRID, CELLS, schedule_after, sha
from reliability_contrast import bodies
from reliability_transfer import concatenate, PINCH


def preview(hand, cmd, seen, dream):
    n = len(hand)
    if (hand.shape != (n, CUT+1, 8) or cmd.shape != (n, END, 13)
            or seen.shape != (n, 3, 2, 3, 8) or dream.shape != seen.shape):
        raise ValueError("Require a nine-tick history and a complete proposal")
    if not all(np.isfinite(v).all() for v in (hand, cmd, seen, dream)):
        raise ValueError("Incomplete inputs")
    z = Rotation.from_quat(hand[...,3:7].reshape(-1,4), scalar_first=True).as_matrix()
    tip = hand[...,:3] + PINCH*z[...,2].reshape(n,CUT+1,3)
    move = cmd[:,:CUT,:3].astype(float) + PINCH*cmd[:,:CUT,[5,8,11]].astype(float)
    return dict(hand=hand, seen=seen, dream=dream, sent=cmd[:,:CUT,12], past=project(tip),
                intended=project(move))


def actions(cmd, kind):
    from unittest.mock import patch
    if kind not in ("large","small") or cmd.shape[1:] != (END, 13):
        raise ValueError("Unknown movement or trajectory")
    method = schedule_after if kind=="large" else small.schedule
    with patch.object(small, "RAMP", CLUSTER_RAMP):
        u = [method(c[CUT:]) for c in cmd]
    poses, grip = (np.stack(q)[:,:,:AHEAD].astype(float) for q in zip(*u, strict=True))
    paths = poses[...,:3]+PINCH*poses[...,[5,8,11]]
    return dict(tip=project(paths), grip=np.clip(grip,0.,1.))


def scoring(ref, names, count):
    index = bodies(names)
    points = ref["positions"][:,:,[0,AHEAD]][:,:,:,np.maximum(index,0)]
    if points.shape != (len(points),count,2,3,3):
        raise ValueError("Mismatched simulator trajectories")
    np.testing.assert_array_equal(points[:,:,0], np.broadcast_to(points[:,:1,0],points[:,:,0].shape))
    projected = project(points)
    keep = np.broadcast_to(index>=0, (len(points),3))
    return dict(truth=projected[:,:,1]-projected[:,:,0], mask=keep,
                physical=1000.*(points[:,:,1]-points[:,:,0]))


def archive(src, rgb, ref, profile):
    with np.load(src, allow_pickle=False) as tape, np.load(rgb, allow_pickle=False) as c:
        m = json.loads(str(tape["info"]))
        assert m["passed"] and m["maximum_error"] == 0. and m["digest"] == str(tape["original_sha"])
        calls = np.flatnonzero(tape["length"] >= END)
        np.testing.assert_array_equal(calls, ref["call"])
        start = tape["start"][calls]
        np.testing.assert_array_equal(start+CUT, ref["tick"])
        np.testing.assert_array_equal(c["times"], TRACK_TIMES)
        np.testing.assert_array_equal(c["profiles"], PROFILES)
        rows = np.searchsorted(c["call"], calls)
        np.testing.assert_array_equal(c["call"][rows], calls)
        np.testing.assert_array_equal(c["sampler"][rows], tape["seed"][calls])
        observed = c["obs"][rows][:,[TRACK_TIMES.index(t) for t in IMAGES],profile]
        predicted = c["pred"][rows][:,[TRACK_TIMES.index(t) for t in IMAGINED],profile]
        state = np.column_stack((tape["hand"], tape["finger"]))[start[:,None]+np.arange(CUT+1)]
        command = np.column_stack((tape["pose"], tape["grip"]))[start[:,None]+np.arange(END)]
        if m["split"] != "train":
            body = [m["names"].index(q) for q in ref["objects"]]
            positions = tape["object_xyz"][start[:,None]+np.arange(CUT, END+1)][:,:,body]
            np.testing.assert_array_equal(ref["positions"][:,0], positions)
    return state.astype(float), command, observed.astype(float), predicted.astype(float), m


def crossed(src, ref, profile, expected):
    with np.load(src, allow_pickle=False) as f:
        m = json.loads(str(f["metadata"]))
        assert m["protocol"] == expected and m["offset"] in (69, 93)
        np.testing.assert_array_equal(f["objects"], ref["objects"])
        np.testing.assert_array_equal(ref["cell"], CELLS)
        np.testing.assert_array_equal(ref["call"], [m["call"]]*4)
        np.testing.assert_array_equal(ref["positions"][:,0], f["positions"][:4,CUT:END+1])
        state = np.concatenate([f["hand"][:4,:CUT+1], f["grip"][:4,:CUT+1,None]], -1)
        command = f["commands"][:4,:END]
        initial = describe(f["initial_camera"])[profile]
        ix = [list(f["readings"]).index(t) for t in IMAGES[1:]]
        observed = np.stack([[initial]+[describe(x)[profile] for x in row] for row in f["observed"][:4,ix]])
        ix = [list(f["frames"]).index(t) for t in IMAGINED]
        predicted = np.stack([[describe(x)[profile] for x in row] for row in f["imagined"][:4,ix]])
    return state.astype(float), command, observed.astype(float), predicted.astype(float), m


def supervision(root, path, spec, ref, profile):
    """Use matched CPU camera pairs. The original tape still supplies all inputs."""
    with np.load(root/"midpoint"/path.name, allow_pickle=False) as f:
        assert str(f["protocol"]) == spec and str(f["reference"]) == sha(path)
        assert str(f["source"]) == str(ref["source"]) and "llvmpipe" in str(f["renderer"]).lower()
        for key in ("task", "scene", "call", "tick", "cell", "actions"):
            np.testing.assert_array_equal(f[key],ref[key])
        shots = f["camera"][:,:,profile,0].astype(float)
        if shots.shape != (len(ref["call"]),1+len(GRID),3,8):
            raise ValueError("Incomplete camera pairs")
        job = np.repeat(str(f["job"]),len(shots))
    mask = (shots[:,1:,:,0]>0.) & (shots[:,:1,:,0]>0.)
    delta = (shots[:,1:,:,1:3]-shots[:,:1,:,1:3])*mask[...,None]
    return dict(change=delta, valid=mask, job=job)


def files(root, phase):
    if phase in ("train","pilot","eval"):
        start,n = {"train":(2100,32),"pilot":(2000,4),"eval":(2200,8)}[phase]
        return "archive", [root/"tapes"/f"{t}-{i}.npz" for t in ORIGINS for i in range(start,start+n)]
    if phase not in ("source","held"):
        raise ValueError(phase)
    tasks = ORIGINS if phase=="source" else NEW_TASKS
    paths = [root/"cross"/f"{t}-{s}-{k}.npz" for t in tasks for s in (4012,4013,4016) for k in (3,4)]
    if phase=="source":
        paths = [p for p in paths if (root/"continuation-cross"/p.name).is_file()
                 and (root/"small-cross"/p.name).is_file()]
    elif len(list((root/"cross").glob("*.npz"))) != 108:
        raise ValueError("Wait for all 18 tasks before transfer")
    return "cross", paths


def load(root, phase, profile=0, partial=False):
    from gentle_data import validate
    spec, reference = protocol(root/"midpoint")
    expected = sampling(root/"cross-audit")
    smaller = recorded_spec(root/"midpoint"/"small")
    mode, paths = files(root, phase)
    if partial:
        if phase!="train":
            raise ValueError("Partial runs support development fits only")
        paths = [p for p in paths if (root/"midpoint"/p.name).is_file()]
    rows, plans, targets, labels = [], [], [], []
    for src in paths:
        path = root/("continuation-"+mode)/src.name
        with np.load(path, allow_pickle=False) as f:
            assert bool(f["verified"]) and str(f["protocol"]) == reference and str(f["source"]) == sha(src)
            np.testing.assert_array_equal(f["actions"], GRID)
            ref = {k:f[k] for k in f.files if phase!="train" or k not in ("positions","events","contacts","outcome")}
        if mode=="archive":
            h,command,seen,dream,info = archive(src,root/"colors"/src.name,ref,profile)
            assert info["split"]==phase
        else:
            h,command,seen,dream,info = crossed(src,ref,profile,expected)
        for k in ("task","scene"):
            assert info[k] == ref[k].item()
        rows.append(dict(task=np.repeat(info["task"],len(h)), scene=np.repeat(info["scene"],len(h)),
                         call=ref["call"], cell=ref["cell"]))
        plans.append(dict(**preview(h,command,seen,dream), command=command))
        if phase=="train":
            labels.append(supervision(root,path,spec,ref,profile))
        else:
            other = validate(root/("small-"+mode)/src.name, path, src, smaller)
            labels.append(scoring(ref, ref["objects"], len(GRID)))
            targets.append(scoring(other, ref["objects"], len(small.GRID)))
    d, x = concatenate(rows), concatenate(plans)
    count = len(d["task"])
    keys = set(zip(*(d[k] for k in ("task","scene","call","cell")),strict=True))
    if len(keys)!=count or (not partial and count!={"train":1020,"pilot":120,"eval":251,
                                                  "source":len(paths)*4,"held":384}[phase]):
        raise ValueError("Repeated or missing samples")
    cmd = x.pop("command")
    movements = {"large":actions(cmd,"large")}
    out = {"large":concatenate(labels)}
    if phase!="train":
        movements["small"] = actions(cmd,"small")
        out["small"] = concatenate(targets)
        for k in ("truth","physical"):
            np.testing.assert_array_equal(out["large"][k][:,0],out["small"][k][:,0])
    return d,x,movements,out


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("phases",nargs="+")
    args = ap.parse_args()
    for q in args.phases:
        d,x,p,y = load(args.root,q)
        print(q,len(d["task"]),{k:v.shape for k,v in x.items()},list(p),flush=True)
