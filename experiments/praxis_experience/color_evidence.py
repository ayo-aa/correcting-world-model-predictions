"""Measure color-defined object tracks in native-resolution camera frames.

No simulator object state enters a feature. Masks are image-only summaries for
colored objects in the two recorded tasks. Missing colors have a visibility
flag and a zero vector. A second color guard checks robustness to threshold.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import io
import json
import os
import shutil
import time
import numpy as np
from scipy import ndimage

HORIZONS=(3,6,12,18)
TRACK_TIMES=(0,3,6,9,12,15,18)
PROFILES=((1.35,21),(1.6,28))
FIELDS=("visible","x","y","area","sigma_x","sigma_y","gap","purity")
EXAMPLES=(("peg_in_hole_6mm",2000),("stack_three_blocks",2000),
          ("peg_in_hole_6mm",2100),("stack_three_blocks",2100))


def describe(canvas):
    if canvas.shape!=(224,832,3) or canvas.dtype!=np.uint8:
        raise ValueError("Invalid frame")
    x=canvas.astype("i2")
    out=np.zeros((len(PROFILES),2,3,len(FIELDS)),np.float32)
    for k in range(3):
        high=x[:,:,k]
        other=np.maximum(x[:,:,(k+1)%3],x[:,:,(k+2)%3])
        gap=high-other
        for j,(ratio,minimum) in enumerate(PROFILES):
            # The red criterion rejects the brown table under the softer threshold.
            mask=(high>=40)&(gap>=minimum)&(high>max(1.65 if k==0 else 0.,ratio)*other)
            for c,start in enumerate((0,416)):
                view=mask[:,start:start+416]
                count=int(view.sum())
                if count<5:continue
                lab,n=ndimage.label(view,np.ones((3,3),int))
                areas=np.bincount(lab.ravel())[1:]
                obj=1+int(np.argmax(areas))
                area=areas[obj-1]
                if area<5 or area>20000:continue
                y,xpos=np.where(lab==obj)
                out[j,c,k]=[1,xpos.mean(),y.mean(),area,xpos.std(),y.std(),
                          gap[y,xpos+start].mean(),area/count]
    return out


def capture(job):
    folder,dest=job
    meta=json.loads((folder/"summary.json").read_text())
    record=dest/(folder.name+".npz")
    if record.exists():
        raise FileExistsError(record)
    if shutil.disk_usage(dest).free<2*1024**3:
        raise OSError("Storage reserve")
    saved=[];t=time.monotonic()
    for i in range(meta["calls"]):
        with np.load(io.BytesIO((folder/f"call_{i:03d}.npz").read_bytes()),allow_pickle=False) as x:
            if len(x["executed_row"])<=max(TRACK_TIMES):continue
            f=x["predicted_canvas"];r=x["observed_canvas"]
            prior=np.stack([describe(f[q]) for q in TRACK_TIMES])
            real=np.stack([describe(r[q]) for q in TRACK_TIMES])
            saved.append((i,int(x["seed"]),prior,real))
            if (meta["task"],meta["scene_seed"]) in EXAMPLES and i in (0,2,3,4,5,6):
                path=dest/"illustrations"/f"{folder.name}-{i}.npz"
                np.savez_compressed(path,observed=r[[0,6,12,18]],imagined=f[[0,6,12,18]],
                           object_xyz=x["object_xyz"][[0,6,12,18]],task=meta["task"],
                           tick=int(x["pre_step_tick"][0]),seed=meta["scene_seed"])
    call,sampler,pred,obs=map(np.stack,zip(*saved))
    with record.with_suffix(".partial").open("wb") as stream:
        np.savez_compressed(stream,call=call,sampler=sampler,pred=pred,obs=obs,
                           times=TRACK_TIMES,fields=FIELDS,profiles=PROFILES)
    record.with_suffix(".partial").replace(record)
    return folder.name,len(saved),round(time.monotonic()-t,1)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--workers",type=int,default=6)
    a=p.parse_args()
    meta=json.loads((a.source/"settings.json").read_text())
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/"illustrations").mkdir(exist_ok=True)
    tasks=[(a.source/f"{c['task']}-{c['seed']}",a.output) for c in meta["cases"]]
    jobs=[(p,d) for p,d in tasks if not (d/(p.name+".npz")).exists()]
    assert len(tasks)==88
    total=0
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for i,(name,n,t) in enumerate(pool.map(capture,jobs)):
            total+=n
            print(i+1,name,n,t,flush=True)
    print("Processed",total,"new calls",flush=True)


if __name__=="__main__":
    main()
