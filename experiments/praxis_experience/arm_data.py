"""Join the frozen observations to independent arm trials.

Keep the outcome of a single support action separate from all eight queries.
Probe sensors stop at the analysis horizon. The simulated camera marker returns
whole-pixel differences even through occlusion. The proprio-only variant
removes this privileged measurement. No current query trajectory is a feature.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np

from arm_branches import WORLDS,BASE,MOVES,PROBES,HORIZONS,perturb
from arm_protocol import H,MODES
from image_tracks import read_colors,project
from native_panel import load_data
from online_feedback import sensors
from surface_analysis import sha

EXPECTED="e4ff50195e3b5fdae69c754bb5bc02d501d4156e02445a30861069a1c1400357"


def plan(root,p):
    path=root/"arm-plan"/"protocol.json"
    if sha(path)!=EXPECTED:raise ValueError("Arm protocol has changed")
    cfg=json.loads(path.read_text())
    for n,d in cfg["source"].items():
        if sha(Path(__file__).with_name(n))!=d:raise ValueError(n)
    for m in p.meta:
        if m["digest"]!=cfg["original_states"][m["name"]]:raise ValueError(m["name"])
    return cfg


def read(root,p,h):
    shape=(len(p.group),len(WORLDS),len(MOVES))
    j=p.index(h)
    xyz=np.zeros(shape+(3,3),np.float32)
    hand=np.empty(shape+(j+1,4),np.float32)
    hits=np.empty(shape,bool)
    flags=np.empty(shape+(3,),bool)
    mask=np.zeros((len(p.group),3),bool)
    code=sha(Path(__file__).with_name("arm_branches.py"))
    request=[]
    for g,m in enumerate(p.meta):
        ix=np.flatnonzero(p.group==g)
        name=m["name"]+".npz"
        names=[n for n in m["names"] if n!="board"]
        which=[2] if len(names)==1 else [0,1,2]
        with np.load(root/"local"/name,allow_pickle=False) as ref, np.load(root/"arm"/name,allow_pickle=False) as f:
            for key,v in [("sampler",p["seed"][ix]),("call",p["call"][ix]),
                ("tick",p["tick"][ix]),("code",code),("objects",names),
                ("source_job",m["job"]),("original_sha",m["digest"]),("split",m["split"]),
                ("worlds",WORLDS),("moves",MOVES),("horizons",HORIZONS),
                ("task",m["task"]),("scene",m["scene"]),("start_sha",ref["start_sha"])]:
                np.testing.assert_array_equal(f[key],v)
            assert f["nominal_bitwise"] and len(set(f["start_sha"]))==len(ix)
            pos=f["positions"]
            np.testing.assert_array_equal(pos[:,BASE,0],p["objects"][ix,:,:len(names)])
            # Both simulation studies include the very same nominal branch.
            gi=np.where(np.all(ref["worlds"]==[1.,1.],axis=-1))[0].item()
            ai=np.where(ref["multipliers"]==1.)[0].item()
            np.testing.assert_array_equal(f["sensor"][:,BASE,0],ref["sensor"][:,gi,ai])
            movement=(pos[:,:,:,j]-p["object0"][ix,None,None,:len(names)])*1000.
            for o,c in enumerate(which):
                xyz[ix,:,:,c]=movement[:,:,:,o]
                mask[ix,c]=True
            hand[ix]=f["sensor"][:,:,:,:j+1]
            hits[ix]=f["success"][:,:,:,j]
            flags[ix]=f["flags"]
        with np.load(root/"tapes"/name,allow_pickle=False) as tape:
            np.testing.assert_equal(str(tape["original_sha"]),m["digest"])
            poses=tape["pose"]
            grip=tape["grip"]
            for i in ix:
                start=p["tick"][i]
                width=tape["proposed"][p["call"][i]]
                raw=poses[start:start+width]
                steps=len(p["commands"][i])
                np.testing.assert_array_equal(raw[:steps],p["commands"][i,:,:12])
                np.testing.assert_array_equal(grip[start:start+steps],p["commands"][i,:,-1])
                request.append(perturb(raw))
    assert np.isfinite(hand).all() and np.isfinite(xyz).all()
    return xyz,hand,mask,hits,flags,np.stack(request).astype(float)


def prepare(root,h=H):
    p=load_data(root/"audit")
    spec=plan(root,p)
    xyz,hand,mask,hits,flags,arm=read(root,p,h)
    obs,dream=read_colors(p,root/"colors")
    nominal,_,_,_,keep,_,features=sensors(p,h,obs,dream,0)
    np.testing.assert_array_equal(keep,mask)
    n=len(p.group)
    cutoff=len(PROBES)
    mapping=np.where((mask.sum(1)==1)[:,None],0,np.arange(3)[None])
    ref=p["object0"][np.arange(n)[:,None],mapping].astype(float)
    support=xyz[:,:,:cutoff].astype(float)
    marker=np.rint(project(ref[:,None,None]+.001*support))-np.rint(project(ref))[:,None,None]
    marker*=mask[:,None,None,:,None]
    ticks=np.asarray(HORIZONS[:p.index(h)+1])
    cmd=arm[:,:cutoff]
    def select(delay):
        return cmd[:,:,np.maximum(ticks-1-delay,0),:3]
    expected=np.stack([select(d) for d in range(5)],axis=-2)
    req=arm[:,cutoff:,h-1,:3]
    delta=(req[:,::2]-req[:,1::2])*1000.
    start=p["hand0"][:,:3]
    # All alternative commands are known before any physical measurement.
    extra=np.column_stack([delta.reshape(n,-1),np.diff(cmd[:,0,:h,:3],axis=1).sum(1),
              p["commands"][:,[0,h-1],-1],cmd[:,0,h-1,:3]-start])
    common=np.concatenate([features["history"],np.broadcast_to(extra[:,None],(n,3,extra.shape[-1]))],axis=2)
    trial=SimpleNamespace(support=support,readings=hand[:,:,:cutoff].astype(float),
                 marker=marker,nominal=nominal,expected=expected,common=common,mask=mask,
                 forecast=features["video"][:,:,-5:].copy(),start=start,ticks=ticks)
    return SimpleNamespace(p=p,spec=spec,h=h,arm=arm,trial=trial,mask=mask,
            y=xyz[:,:,cutoff:].astype(float),hits=hits,flags=flags)


def lag_error(t,rows,world,probe):
    """Distance from each of five possible delayed commands, in millimeters."""
    measured=t.readings[rows,world,probe]
    diff=measured[:,:,None,:3]-t.expected[rows,probe]
    return 1.e3*diff


def features(t,rows,world,obj,mode,probe=0,matched=None):
    """Accept only a support table. Query outcomes are stored outside it."""
    if mode not in MODES:raise KeyError(mode)
    z=[t.common[rows,obj]]
    if mode in ("prior_video","experience_video","residual"):
        z.append(t.forecast[rows,obj])
    if mode=="proprio_video":z.append(t.forecast[rows,obj])
    if mode.startswith("matched_"):
        assert matched is not None and np.all(matched[rows]!=rows)
        z.append(t.forecast[matched[rows],obj])
    if mode not in ("prior","prior_video","matched_prior"):
        recorded=t.readings[rows,world,probe]
        error=lag_error(t,rows,world,probe)
        dist=np.linalg.norm(error,axis=3)
        diff=recorded[:,:,:3]-t.start[rows,None]
        z.extend([recorded.reshape(len(rows),-1),diff.reshape(len(rows),-1)*1.e3,
                  error[:,:,0].reshape(len(rows),-1),dist.reshape(len(rows),-1),
                  dist.mean(1).argmin(-1)[:,None]])
        if mode not in ("proprio","proprio_video"):
            move=t.marker[rows,world,probe,obj]
            z.append(move)
        if mode=="residual":
            if probe!=0:raise ValueError("Only the original command has a matched video")
            z.append(move-t.nominal[rows,obj])
        if mode=="perfect_observation":z.append(t.support[rows,world,probe,obj])
    x=np.column_stack(z)
    assert np.isfinite(x).all()
    return x.astype("f4")
