"""Independent movement pairs for likelihood training, built only from the six fit tasks.

Use one reset per response with a common scene prefix. The simulator supplies
the same arm on four distinct tasks. Only the features and paired assignment
are visible to training. No scene outcome or arm parameter is a training label.
"""
from __future__ import annotations
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import os
import numpy as np
from collect_response import sha, SETTINGS_SHA
from joint_stream import worker
from joint_response import require
from response_design import GROUPS

HERE=Path(__file__).resolve().parent
FILES=("joint_corpus.py","joint_stream.py","joint_response.py","contact_panel.py",
       "collect_response.py","response_design.py")
SPLITS={"train":(4096,1390810,16,0),"select":(512,1390811,4,16)}
MOVES=4


def draw(rng,n):
    """Draw independent altered arms from the prescribed motor families."""
    p=rng.uniform([[-.012],[-.40]],[[.012],[.60]],size=(n,2,7))
    family=rng.integers(0,4,size=n)
    p[family==0,1]=0.
    p[family==1,0]=0.
    return p


def plan(runs,split):
    n,seed,count,start=SPLITS[split]
    rr=np.random.default_rng(seed)
    arms=draw(rr,n)
    data=json.loads((runs/"contact-scenes-v1/complete.json").read_text())
    require(data["settings"]==SETTINGS_SHA,"Wrong settings")
    scenes=[]
    for task in GROUPS["train"]:
        pool=sorted([r for r in data["rows"] if r["role"]=="fit" and r["task"]==task],key=lambda r:r["scene"])
        require(len(pool)==20,"Unexpected number of fitting scenes")
        scenes.extend(pool[start:start+count])
    task_ids=rr.random((n,6)).argsort(axis=1)[:,:MOVES]
    index=count*task_ids+rr.integers(count,size=(n,MOVES))
    assignments=[(entry,np.argwhere(index==j)) for j,entry in enumerate(scenes)]
    require(all(len(ids)>0 for _,ids in assignments) and len(set(e["scene"] for e in scenes))==6*count,
            "Scene coverage failed")
    return arms,assignments


def run(runs,dest,split,workers):
    require(not os.environ.get("SLURM_JOB_GPUS") and 0<workers<=int(os.environ["SLURM_CPUS_PER_TASK"]),
            "Use allocated CPU cores")
    settings=runs/"option-b-capture-v2/settings.json"
    require(sha(settings)==SETTINGS_SHA,"Simulator settings changed")
    cfg=json.loads(settings.read_text())["config"]
    arms,data=plan(runs,split)
    jobs=[(cfg,runs,dest,"pair",entry,ids,arms[ids[:,0]]) for entry,ids in data]
    dest.mkdir(exist_ok=False)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=list(pool.map(worker,jobs))
    require(sum(r["count"] for r in rows)==MOVES*len(arms) and
            all(sha(dest/r["file"])==r["sha"] for r in rows),"Incomplete collection")
    report=dict(format="joint-corpus-v1",split=split,n=len(arms),rows=rows,settings=SETTINGS_SHA,
                source=sha(runs/"contact-scenes-v1/complete.json"),job=os.environ["SLURM_JOB_ID"],
                programs={name:sha(HERE/name) for name in FILES})
    (dest/"complete.json").write_text(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+"\n")


def read(runs,split):
    path=runs/f"joint-corpus-{split}-v1"
    report=json.loads((path/"complete.json").read_text())
    n=SPLITS[split][0]
    require(report["format"]=="joint-corpus-v1" and report["split"]==split and report["n"]==n
            and report["source"]==sha(runs/"contact-scenes-v1/complete.json")
            and report["settings"]==SETTINGS_SHA and report["programs"]=={k:sha(HERE/k) for k in FILES},
            "Changed input data or collector")
    _,allocation=plan(runs,split)
    u=np.full((n,MOVES,13,7),np.nan)
    y=np.full_like(u,np.nan)
    seen=np.zeros((n,MOVES),int)
    for (entry,ids),row in zip(allocation,report["rows"],strict=True):
        file=path/entry["file"]
        require(file.parent==path and row["file"]==entry["file"] and row["task"]==entry["task"]
                and row["scene"]==entry["scene"] and row["source"]==entry["sha"]
                and row["sha"]==sha(file) and row["count"]==len(ids) and row["bank"]=="pair",
                "Wrong measurement or scene")
        with np.load(file,allow_pickle=False) as z:
            np.testing.assert_array_equal(z["ids"],ids)
            idx=tuple(ids.T)
            seen[idx]+=1
            u[idx]=z["command"]
            y[idx]=z["observed"]
    require((seen==1).all() and np.isfinite(u).all() and np.isfinite(y).all(),"Incomplete data")
    return u,y


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("runs",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--split",choices=SPLITS,required=True)
    p.add_argument("--workers",type=int,required=True)
    run(**vars(p.parse_args()))
