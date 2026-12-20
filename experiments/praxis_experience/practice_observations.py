"""Audit the H100 training forks and expose measured inputs and labels separately.

Only the training images and poses select inputs. Exact simulator coordinates
are accessible here for auditing the original paths, and stay out of the
learning interface. The alternative commands are fixed before simulation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from contrast_practice import ELIGIBLE, MODES, TASKS, STEPS, freeze, schedule, sha
from color_evidence import PROFILES, FIELDS, TRACK_TIMES
from reliability_transfer import concatenate

TAKE = [TRACK_TIMES.index(t) for t in STEPS]
EXPOSE = ("hand","now","video","commands")
OBSERVE = ("camera",)
INDEX = ("task","scene","call")
TRAIN = {f"{task}-{scene}.npz" for task in TASKS for scene in range(2100,2132)}


def separate(data):
    """Hide training labels, task identifiers and physical coordinates from queries."""
    return tuple({k:data[k] for k in keys} for keys in (EXPOSE,OBSERVE,INDEX))


def audit_episode(f, tape, ref, colors, name, spec):
    check = np.testing.assert_array_equal
    m = json.loads(str(tape["info"]))
    task,scene = str(f["task"]),int(f["scene"])
    if (name!=f"{task}-{scene}.npz" or name not in TRAIN or m["split"]!="train" or
        not m["passed"] or m["maximum_error"]!=0. or m["task"]!=task or m["scene"]!=scene or
        m["digest"]!=str(tape["original_sha"]) or str(f["protocol"])!=spec):
        raise ValueError("Practice belongs to the 64 verified training episodes only")
    call = np.flatnonzero(tape["length"]>=ELIGIBLE)
    start = tape["start"][call]
    n = len(call)
    for x,y in ((f["modes"],MODES),(f["times"],STEPS),(f["call"],call),
                (f["tick"],start),(f["sampler"],tape["seed"][call]),(f["objects"],[s for s in m["names"] if s!="board"]),
                (ref["call"],call),(ref["tick"],start),(ref["seed"],f["sampler"]),
                (colors["call"],call),(colors["sampler"],f["sampler"]),(colors["times"],TRACK_TIMES),
                (colors["fields"],FIELDS),(colors["profiles"],PROFILES)):
        check(x,y)
    if m["eligible"]!=n:
        raise ValueError("Missing training decision")
    steps = start[:,None]+np.array(STEPS)
    obs = np.column_stack([tape["hand"],tape["finger"]])
    check(ref["hand0"],obs[start].astype(ref["hand0"].dtype))
    check(f["actual"][:,0],tape["object_xyz"][steps][:,:,:len(f["objects"])])
    np.testing.assert_allclose(f["sensor"][:,0],obs[steps],rtol=1.e-6,atol=1.e-7)
    full = np.column_stack([tape["pose"],tape["grip"]])
    query = full[start[:,None]+np.arange(ELIGIBLE)]
    check(query[:,:18],ref["commands"])
    for j,k in enumerate(call):
        cmd,param = schedule(query[j],task,scene,k)
        check(f["commands"][j],cmd)
        np.testing.assert_allclose(f["parameters"][j],param,atol=1.e-13,rtol=1.e-13)
    shape = (n,len(MODES),len(STEPS),len(PROFILES),2,3,len(FIELDS))
    if f["camera"].shape!=shape or f["now"].shape!=(n,)+shape[3:] or f["flags"].shape!=(n,len(MODES),2):
        raise ValueError("Invalid practice sensors")
    for k in ("camera","now","commands","sensor","actual","parameters"):
        if not np.isfinite(f[k]).all():
            raise ValueError(f"Nonfinite sensor {k}")
    # The original renderer and the software renderer may differ. Use the
    # software rendering for both boundaries of every measured movement.
    observed = colors["obs"][:,[0,*TAKE]]
    rendered = np.concatenate([f["now"][:,None],f["camera"][:,0]],1)
    visible = (observed[...,0]>0)&(rendered[...,0]>0)
    drift = np.linalg.norm(observed[...,1:3]-rendered[...,1:3],axis=-1)
    info = dict(count=n,flags=f["flags"].sum((0,1)),visible=int(visible.sum()),
                camera_error=float(drift[visible].sum()),jobs=[str(f["job"])],
                calls_hit=int(f["flags"].any(axis=(1,2)).sum()))
    x = dict(hand=ref["hand0"],now=f["now"],video=colors["pred"][:,TAKE],commands=f["commands"],
             camera=f["camera"],task=np.repeat(task,n),scene=np.repeat(scene,n),call=call)
    return x,info


def gather(root, full=True):
    spec = freeze(root/"practice-design")
    paths = sorted((root/"practice").glob("*.npz"))
    if not paths or (full and {p.name for p in paths}!=TRAIN):
        raise ValueError("Incomplete practice records")
    data,stats = [],[]
    for p in paths:
        tape = root/"tapes"/p.name
        with np.load(p,allow_pickle=False) as f, np.load(tape,allow_pickle=False) as t, np.load(
                root/"audit"/p.name,allow_pickle=False) as r, np.load(root/"colors"/p.name,allow_pickle=False) as c:
            if str(f["source"])!=sha(tape):
                raise ValueError("Changed source replay")
            x,a = audit_episode(dict(f),dict(t),dict(r),dict(c),p.name,spec)
            data.append(x)
            stats.append(a)
    result = concatenate(data)
    n = len(result["call"])
    if full and n!=1021:
        raise ValueError("Expected 1021 training decisions")
    matched = sum(x["visible"] for x in stats)
    meta = dict(protocol=spec,episodes=len(data),decisions=n,jobs=sorted(set(s["jobs"][0] for s in stats)),
                repeated_states=n*len(MODES),observations=n*len(MODES)*len(STEPS),
                camera_overlap=matched,mean_camera_error=sum(x["camera_error"] for x in stats)/max(1,matched),
                flagged_decisions=sum(s["calls_hit"] for s in stats),
                issues=np.sum([s["flags"] for s in stats],axis=0).tolist())
    return result,meta


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("--partial",action="store_true")
    args = ap.parse_args()
    x,meta = gather(args.root,not args.partial)
    print(json.dumps(meta,sort_keys=True,indent=2))
