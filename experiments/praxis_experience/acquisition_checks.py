"""Replicate the probe selector and interchange the two learned policies.

Use four more independent fold assignments and learner seeds. The test
scenes repeat. These runs check the algorithm's stability on those scenes.
They provide no additional independent observations of robot behavior.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np

import arm_acquisition as acq
from arm_data import prepare
from arm_protocol import H,TEST
from native_panel import load_data
from native_readout import uncertainty
from surface_analysis import sha

SEEDS=(acq.SEED,293882,51494,796665,431006)


def fit(job):
    seed,task,mode,probe,fold,folder=job
    acq.SEED=seed
    return acq.learn((task,mode,probe,fold,folder,False))


def scores(p,root):
    """Evaluate the same probe choices with and without video at readout."""
    idx=np.flatnonzero(p.split=="eval")
    full={}
    with np.load(root/"choices.npz",allow_pickle=False) as f:
        np.testing.assert_array_equal(f["ix"],idx)
        for mode in acq.MODES:
            pred=np.full((len(idx),len(TEST),3,len(acq.METRICS)),np.nan)
            for task in acq.TASKS:
                for j in range(len(acq.PROBES)):
                    file=root/f"{task}-{mode}-{j}-4.npz"
                    with np.load(file,allow_pickle=False) as r:
                        k=np.searchsorted(idx,r["index"])
                        np.testing.assert_array_equal(idx[k],r["index"])
                        np.testing.assert_array_equal(r["worlds"],TEST)
                        assert np.all(p.task[idx[k]]==task)
                        pred[k,:,j]=r["loss"]
            assert np.isfinite(pred).all()
            for selector in acq.MODES:
                for rule in ("predicted","decision","fixed","fixed_choice","physical","original"):
                    choice=f[selector+"_"+rule]
                    trial=pred[np.arange(len(idx)),:,choice]
                    full[(mode,selector,rule)]=np.array([trial[p.group[idx]==i].mean((0,1))
                                                for i in np.unique(p.group[idx])])
    return full


def summarize(root,folders,out):
    p=load_data(root/"audit")
    groups=np.unique(p.group[p.split=="eval"])
    scene=np.array([p.meta[g]["scene"] for g in groups])
    rows=[scores(p,r) for r in folders]
    history,video=acq.MODES
    main=(video,video,"predicted")
    comparison={
       "fixed_to_active":((video,video,"fixed"),main),
       "physical_to_active":((video,video,"physical"),main),
       "original_to_active":((video,video,"original"),main),
       "decision_optimized":((video,video,"fixed_choice"),(video,video,"decision")),
       "video_at_selection":((video,history,"predicted"),main),
       "video_at_readout":((history,video,"predicted"),main),
       "video_at_both":((history,history,"predicted"),main),
       "selection_without_video":((history,history,"fixed"),(history,history,"predicted"))}
    result={}
    for name,(before,after) in comparison.items():
        gap=np.array([data[before]-data[after] for data in rows])
        measures={}
        for j,k in enumerate(acq.METRICS):
            measures[k]=dict(gain=uncertainty(scene,gap[:,:,j].mean(0)),
                        by_run=gap[:,:,j].mean(1).tolist(),
                        before=float(np.mean([r[before][:,j].mean() for r in rows])),
                        after=float(np.mean([r[after][:,j].mean() for r in rows])))
        result[name]=measures
        print(name,{k:[round(q,4) for q in v["gain"]] for k,v in measures.items()},flush=True)
    (out/"robust.json").write_text(json.dumps(result,allow_nan=False,indent=2)+"\n")


def main():
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("root",type=Path)
    q.add_argument("out",type=Path)
    q.add_argument("--workers",type=int,default=2)
    a=q.parse_args()
    a.out.mkdir(exist_ok=True)
    original=a.root/"arm-active"
    spec=a.out/"spec.json"
    settings=dict(seeds=list(SEEDS),original=sha(original/"policy.json"),
         code=sha(Path(__file__)),method="same 16 evaluation episodes, new folds and predictors")
    if spec.exists():
        if settings!=json.loads(spec.read_text()):raise ValueError("Changed settings")
    else:spec.write_text(json.dumps(settings,indent=2)+"\n")
    table=prepare(a.root,H)
    folders=[original]
    with ProcessPoolExecutor(max_workers=a.workers,initializer=acq.worker_init,initargs=(a.root,H)) as pool:
        for seed in SEEDS[1:]:
            folder=a.out/f"trial-{seed}"
            folder.mkdir(exist_ok=True)
            folders.append(folder)
            jobs=[(seed,t,m,i,j,folder) for m in acq.MODES for t in acq.TASKS
                  for j in range(5) for i in range(len(acq.PROBES))]
            for k,item in enumerate(pool.map(fit,jobs),1):
                if k%10==0:print(seed,k,item,flush=True)
            acq.SEED=seed
            acq.summary(table,folder,False)
            summarize(a.root,folders,a.out)


if __name__=="__main__":main()
