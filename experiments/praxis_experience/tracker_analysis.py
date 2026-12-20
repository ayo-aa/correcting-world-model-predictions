"""Repeat the camera study with a separate frozen point tracker.

Initial points use the same color detections as the first analysis. Afterwards
each image stream supplies its own tracks. The first analysis uses all valid
starting points. A sensitivity analysis requires visibility at the endpoint.
No target-state coordinates enter the tracker or the learning features.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np

import cross_task_readout as crossed
import online_feedback as online
from image_tracks import read_colors
from native_panel import load_data
from native_readout import digest
from color_evidence import TRACK_TIMES

TIMES=(12,3,6,18)
PRIMARY=0


def read_points(p,root):
    # The reference start frame is identical for both streams and is the
    # only real image entering a forecast about the current interaction.
    obs,_=read_colors(p,root)
    anchor=obs[:,0,0,0].copy()
    valid=anchor[:,:,0]>0
    valid[p.task=="peg_in_hole_6mm",:2]=False
    result=np.zeros((2,)+obs.shape,float)
    result[:,:,:,0,0]=anchor[None,:,None]
    result[:,:,:,1,0]=anchor[None,:,None]
    source=digest(Path(__file__).with_name("point_readout.py"))
    expected_id=None
    seen=set()
    for i,g in enumerate(p.group):
        k=int(p["call"][i])
        prefix=p.meta[g]["name"]
        path=root.parent/"tracker"/(prefix+f"-{k:03d}.npz")
        assert path not in seen
        seen.add(path)
        with np.load(path,allow_pickle=False) as f:
            assert int(f["call"])==k and int(f["sampler"])==int(p["seed"][i])
            assert str(f["source_sha"])==source and int(f["clip_length"])==19
            if expected_id is None:expected_id=str(f["tracker"])
            assert str(f["tracker"])==expected_id
            np.testing.assert_array_equal(f["valid"],valid[i])
            np.testing.assert_array_equal(f["xy"],anchor[i,:,1:3])
            for j,role in enumerate(("observed","forecast")):
                track=f[role][list(TRACK_TIMES)]
                assert np.isfinite(track).all() and track.shape==(len(TRACK_TIMES),3,4)
                assert np.all((track[...,2:]>=0)&(track[...,2:]<=1))
                for mode in (0,1):
                    a=result[j,i,:,mode,0]
                    # The actual t=0 centroid is fixed. A centered track avoids
                    # including a tracker initialization shift in motion.
                    a[:,:,0]=valid[i]
                    a[:,:,1:3]+=track[...,:2]-track[0,:,:2]
                    if mode==1:a[1:,:,0]*=(track[1:,:,2]>=.5)
                    a[a[:,:,0]==0]=0.
    assert len(seen)==len(p.group)
    return result[0],result[1]


def fit(job):
    with patch.object(crossed,"read_colors",read_points):
        return crossed.run_one(job)


def evaluate(a):
    root=a.root
    out=a.out
    out.mkdir(exist_ok=True,parents=True)
    specification=out/"protocol.json"
    dependencies=["cross_task_readout.py","online_feedback.py","point_readout.py","native_panel.py",
                  "image_tracks.py","native_readout.py","color_evidence.py","tracker_analysis.py"]
    cfg=dict(code={s:digest(Path(__file__).with_name(s)) for s in dependencies},
             primary_h=TIMES[0],primary_mode=PRIMARY,secondary_horizons=list(TIMES[1:]),
             profiles=["initial detection","initial detection and endpoint visibility at least 0.5"],
             primary_contrast="other task video minus history",error_control="feedback minus raw_past",
             scoring="all named movable objects, average decisions within episode, group by scene",
             reps=crossed.REPEATS)
    if specification.exists():
        if json.loads(specification.read_text())!=cfg:raise ValueError("Specification has changed")
    else:
        specification.write_text(json.dumps(cfg,indent=2)+"\n")
    if a.plan:return
    p=load_data(root/"audit")
    actual,dream=read_points(p,root/"colors")
    for mode in (PRIMARY,1):
        for h in TIMES:
            sub=out/f"h{h}-profile{mode}"
            if not (sub/"online"/"episode.npz").is_file():
                online.run(p,actual,dream,h,mode,sub/"online")
            jobs=[(root,sub,h,mode,key) for key in crossed.REPEATS if not (sub/f"rep-{key}.npz").exists()]
            with ProcessPoolExecutor(max_workers=a.workers) as pool:
                list(pool.map(fit,jobs))
            crossed.score(root,sub,h,mode)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--plan",action="store_true")
    evaluate(p.parse_args())
