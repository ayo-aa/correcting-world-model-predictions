"""Fit calibrated 3D action differences from zero or one observed movement.

The action-effect model learns the three signed displacement coordinates of
each opposite pair. A separate head predicts the displacement magnitude of
each option to support a choice between moving and leaving objects undisturbed.
For the latter head, take the maximum predicted magnitude over named objects.
All fits use only the training scenes and the nine development mechanisms.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from arm_protocol import H,MODES,SEEDS,SCOPES,KNOWN,TEST
from arm_data import prepare,features
from cross_task_readout import matches
from surface_analysis import sha

CACHE=None


def delta(y):
    assert y.shape[-2:]==(8,3)
    return y[...,::2,:]-y[...,1::2,:]


def labels(y):
    # Fit each head separately. The motion magnitudes guide a decision.
    # Their absolute values should have no effect on the split criterion for
    # estimating the finer differences between two commands.
    return delta(y).reshape(-1,12),np.linalg.norm(y,axis=-1)


def grid(keep,conditions,mask):
    rows,objects=np.nonzero(keep[:,None]&mask)
    return (np.repeat(rows,len(conditions)),np.tile(conditions,len(rows)),
            np.repeat(objects,len(conditions)))


def matching(p,tr,ev):
    swap=np.full(len(p.seed),-1,int)
    for group in [tr,ev]:
        ix=np.flatnonzero(group)
        swap[ix]=matches(p,tr,ix)
        assert np.all(group[swap[ix]])
    return swap


def one_fit(X,y,W,Z,seed,trees):
    model=ExtraTreesRegressor(n_estimators=trees,min_samples_leaf=18,
          max_features=.5,random_state=seed,n_jobs=1)
    model.fit(X,y,sample_weight=W/W.mean())
    return model.predict(Z)


def fit(table,task,scope,mode,probe,seed,count,allow_dev=False):
    p=table.p
    tr=p.split=="train"
    ev=(p.split=="eval")&(p.task==task)
    if allow_dev:
        ev=(p.split=="pilot")&(p.task==task)
        tr&=(p.seed<2104)
    if scope=="other":tr&=p.task!=task
    elif scope=="same":tr&=p.task==task
    else:assert scope=="pooled"
    assert set(p.seed[tr]).isdisjoint(p.seed[ev])
    if scope=="other":assert set(p.task[tr]).isdisjoint(p.task[ev])
    a=grid(tr,KNOWN,table.mask)
    b=grid(ev,TEST,table.mask)
    swap=matching(p,tr,ev) if mode.startswith("matched_") else None
    x=features(table.trial,*a,mode,probe,swap)
    z=features(table.trial,*b,mode,probe,swap)
    r,w,o=a
    t=table.y[r,w,:,o,:]
    assert t.shape==(len(x),8,3)
    weights=1./np.bincount(p.group[r])[p.group[r]]
    out=[one_fit(x,y,weights,z,seed,count) for y in labels(t)]
    return b,np.concatenate(out,axis=1)


def init(root,h):
    global CACHE
    CACHE=prepare(root,h)


def run(job):
    folder,scope,mode,probe,seed,trees,small=job
    dest=folder/f"{scope}-{mode}-p{probe}-{seed}.npz"
    if dest.exists():return dest.stem+" cached"
    table=CACHE
    at=time.monotonic()
    p=table.p
    ix=np.flatnonzero(p.split==("pilot" if small else "eval"))
    result=np.zeros((len(ix),len(TEST),3,20),np.float32)
    filled=np.zeros(result.shape[:3],bool)
    for task in np.unique(p.task):
        (r,w,o),prediction=fit(table,task,scope,mode,probe,seed,trees,small)
        cells=(np.searchsorted(ix,r),np.searchsorted(TEST,w),o)
        assert not filled[cells].any()
        result[cells]=prediction
        filled[cells]=True
    np.testing.assert_array_equal(filled,np.broadcast_to(table.mask[ix,None],filled.shape))
    assert np.isfinite(result).all()
    with dest.with_suffix(".partial").open("wb") as f:
        np.savez_compressed(f,pred=result,index=ix,kept=table.mask[ix],scope=scope,
             mode=mode,probe=probe,seed=seed,trees=trees,small=small,h=table.h)
    dest.with_suffix(".partial").replace(dest)
    return dest.stem+" "+str(round(time.monotonic()-at,1))+"s"


def schedule(root,out,h,scope,modes,workers=3,small=False,probe=0,plan_only=False):
    out.mkdir(exist_ok=True,parents=True)
    reps=SEEDS[:1] if small else SEEDS
    trees=8 if small else 80
    protocol=out/"design.json"
    defs=dict(source={n:sha(Path(__file__).with_name(n)) for n in
             ["arm_learning.py","arm_data.py","arm_protocol.py","arm_branches.py","cross_task_readout.py"]},
             h=h,scope=scope,probe=probe,seeds=list(reps),trees=trees,small=small,modes=list(modes))
    if protocol.exists():
        if json.loads(protocol.read_text())!=defs:raise ValueError("Changed fitting options")
    else:
        protocol.write_text(json.dumps(defs,indent=2,allow_nan=False)+"\n")
    print(sha(protocol),flush=True)
    if plan_only:return
    jobs=[(out,scope,m,probe,s,trees,small) for m in modes for s in reps]
    with ProcessPoolExecutor(max_workers=workers,initializer=init,initargs=(root,h)) as pool:
        for name in pool.map(run,jobs):print(name,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--h",type=int,default=H)
    p.add_argument("--scope",choices=SCOPES,default="other")
    p.add_argument("--modes",nargs="+",default=MODES,choices=MODES)
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--probe",type=int,default=0,choices=[0,1,2])
    p.add_argument("--small",action="store_true")
    p.add_argument("--plan",action="store_true")
    a=p.parse_args()
    schedule(a.root,a.out,a.h,a.scope,a.modes,a.workers,a.small,a.probe,a.plan)
