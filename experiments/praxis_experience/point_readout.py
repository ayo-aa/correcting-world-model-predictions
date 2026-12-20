"""Read imagined and executed motion with the locally verified CoTracker3.

Queries come from the starting camera image only. An offline track consumes
the full clip. Executed frames are an evaluation reference. Only completed
clips may enter any subsequent decision. A single geometric crop is shared
by the imagined and measured sequence.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import numpy as np


def initialize(root,threads,device):
    import torch
    from nndl_research.tracking import load_frozen_cotracker
    global TRACKER,DEVICE
    DEVICE=device
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(734)
    model=root/"models"/"cotracker3"
    TRACKER=load_frozen_cotracker(model/"source",model/"scaled_offline.pth",device=device)
    print("Ready",os.getpid(),TRACKER.identity,device,threads,torch.__version__,flush=True)


def track(clip,xy):
    import torch
    from torch.nn import functional as F
    assert clip.shape==(19,224,416,3) and clip.dtype==np.uint8
    assert np.isfinite(xy).all() and len(xy)>0
    assert np.all((xy>=0)&(xy<=[415,223]))
    with torch.inference_mode():
        frames=torch.tensor(np.ascontiguousarray(clip),device=DEVICE,dtype=torch.float32).permute(0,3,1,2)
        q=torch.as_tensor(xy,device=DEVICE,dtype=torch.float32)
        mh,mw=TRACKER.model.model_resolution
        scale=q.new_tensor([(mw-1)/415.,(mh-1)/223.])
        video=F.interpolate(frames,(mh,mw),mode="bilinear",align_corners=True)[None]
        grid=TRACKER.support_points(TRACKER.support_grid,(mh,mw),device=DEVICE)
        pts=torch.cat([(q*scale)[None],grid],dim=1)
        qs=torch.cat([torch.zeros_like(pts[...,:1]),pts],dim=-1)
        coords,vis,conf,_=TRACKER.model(video,qs,iters=TRACKER.iterations,is_train=False)
        assert coords.shape==(1,len(clip),len(xy)+TRACKER.support_grid**2,2)
        a=coords[0,:,:len(xy)]/scale
        v=vis[0,:,:len(xy)].reshape(19,len(xy),1)
        c=conf[0,:,:len(xy)].reshape(19,len(xy),1)
        out=torch.cat([a,v,c],dim=-1).cpu().numpy()
        if not np.isfinite(out).all():
            raise ValueError("Nonfinite track")
        return out


def do(job):
    source,colors,dest,call,check=job
    at=time.monotonic()
    name=source.name
    out=dest/f"{name}-{call:03d}.npz"
    if shutil.disk_usage(dest).free<2*1024**3:
        raise OSError("Shared storage reserve")
    with np.load(colors/(name+".npz")) as f:
        assert int(f["call"][call])==call
        seed=int(f["sampler"][call])
        rgb=f["obs"][call,0,0,0]
        valid=rgb[:,0]>0
        if name.startswith("peg_"):
            valid[:2]=False
        xy=rgb[:,1:3].copy()
    with np.load(source/f"call_{call:03d}.npz",allow_pickle=False) as f:
        assert int(f["seed"])==seed
        original=f["observed_canvas"][:19,:,:416].copy()
        forecast=f["predicted_canvas"][:19,:,:416].copy()
    forecast[0]=original[0]
    assert np.array_equal(forecast[0],original[0])
    both=np.zeros((2,len(forecast),3,4),np.float32)
    if valid.any():
        for j,clip in enumerate([forecast,original]):
            pos=track(clip,xy[valid])
            both[j][:,valid]=pos
            if check and j==0:
                again=track(clip,xy[valid])
                np.testing.assert_allclose(again,pos,rtol=1.e-4,atol=1.e-4)
    with out.with_suffix(".partial").open("wb") as stream:
        np.savez_compressed(stream,forecast=both[0],observed=both[1],valid=valid,xy=xy,
             call=call,sampler=seed,tracker=TRACKER.identity,clip_length=19,
             source_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    out.with_suffix(".partial").replace(out)
    return name,call,int(valid.sum()),round(time.monotonic()-at,2)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("destination",type=Path)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--split",choices=["pilot","train","eval","all"],default="all")
    a=p.parse_args()
    a.destination.mkdir(parents=True,exist_ok=True)
    inputs=a.root/"runs"/"option-b-capture-v2"
    colors=a.root/"runs"/"experience-colors-v1"
    assert a.workers*a.threads<=int(os.environ.get("SLURM_CPUS_PER_TASK","1"))
    assert a.device=="cpu" or a.workers==1
    jobs=[]
    code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for f in sorted(colors.glob("*.npz")):
        src=inputs/f.stem
        meta=json.loads((src/"summary.json").read_text())
        if a.split!="all" and meta["split"]!=a.split:continue
        if a.pilot and meta["scene_seed"]!=2000:continue
        with np.load(f) as rows:
            for k in rows["call"]:
                if a.pilot and k not in (3,4):continue
                result=a.destination/f"{src.name}-{k:03d}.npz"
                if result.exists():
                    with np.load(result) as d:
                        assert str(d["source_sha"])==code and int(d["sampler"])==int(rows["sampler"][k])
                    continue
                jobs.append((src,colors,a.destination,int(k),a.pilot))
    print("Queued clip pairs",len(jobs),flush=True)
    if a.workers==1:
        initialize(a.root,a.threads,a.device)
        for i,j in enumerate(jobs):
            print(i+1,*do(j),flush=True)
    else:
        with ProcessPoolExecutor(max_workers=a.workers,initializer=initialize,
                                initargs=(a.root,a.threads,a.device)) as pool:
            for i,r in enumerate(pool.map(do,jobs)):
                print(i+1,*r,flush=True)
    print("Processed pairs",len(jobs),flush=True)


if __name__=="__main__":
    main()
