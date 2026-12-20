"""Test the existing gripper rules in a privileged, scripted task suite.

Assign each new target seed to an existing held-out source episode before
reading any target scores. The source and target have different layouts.
The 16 tasks absent from gripper training constitute the transfer comparison.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import numpy as np

from grip_transfer import read, plan, TEST, TASKS, UNCHANGED, COMMON
from suite_actuators import tasks, SCENES, CASES, LABELS
from surface_analysis import bootstrap, sha


def schedule(sources):
    ordered=sorted(sources,key=lambda r:(r["seed"],r["source"]))
    assert len(ordered)==len(SCENES)
    return dict(zip(SCENES,ordered,strict=True))


def aggregate(trials,ids):
    data=[trials[k] for k in ids]
    success=np.stack([t["hit"] for t in data],axis=1)
    settings=data[0]["indices"]
    rows={}
    for k,ind in settings.items():
        z=np.take_along_axis(success[:,:,1:],ind[:,None,:,None],axis=-1)[...,0]
        raw=success[:,:,1:,UNCHANGED]
        d=(z.astype(float)-raw).mean((1,2))
        rows[k]=dict(success=int(z.sum()),rescued=int((z&~raw).sum()),
                       lost=int((~z&raw).sum()),interval=bootstrap(np.array(SCENES),d))
    change=np.any(success!=success[:,:,:,UNCHANGED,None],axis=-1)
    return dict(tasks=len(ids),cases=int(success[:,:,1:,0].size),nominal=int(success[:,:,0,UNCHANGED].sum()),
            possible=int(success[:,:,1:].any(-1).sum()),sensitive=int(change[:,:,1:].sum()),
            all_multipliers=success[:,:,1:].sum((0,1,2)).tolist(),by_method=rows)


def analyze(root,suite,out):
    design=schedule(plan(read(root/"grip")))
    index={k:np.stack([v["choices"][k][TEST] for v in design.values()])
           for k in next(iter(design.values()))["choices"]}
    names=tasks()
    tested=[k for k in names if k not in TASKS]
    assert len(tested)==16
    out.mkdir(exist_ok=False,parents=True)
    cfg=dict(assignments={int(s):[r["source"],r["seed"]] for s,r in design.items()},
             tests=tested,multipliers=COMMON.tolist(),code={f:sha(Path(__file__).with_name(f))
                        for f in ("suite_actuators.py","suite_transfer.py","grip_transfer.py")})
    (out/"plan.json").write_text(json.dumps(cfg,indent=2)+"\n")
    results={}
    invalid=[];ticks=0
    for task in names:
        table=[]
        for s in SCENES:
            with np.load(suite/f"{task}-{s}.npz",allow_pickle=False) as f:
                assert str(f["task"])==task and int(f["seed"])==s
                assert str(f["source"])=="ScriptedPick" and f["verified"]
                assert str(f["code"])==cfg["code"]["suite_actuators.py"]
                for key,val in [("multipliers",COMMON),("mechanism",CASES),("fields",LABELS)]:
                    np.testing.assert_array_equal(f[key],val)
                records=f["metrics"]
                assert records.shape==(len(CASES),len(COMMON),len(LABELS))
                assert np.isfinite(records).all()
                assert np.all(records[:,:,5]==len(f["request"]))
                ticks+=int(records[:,:,5].sum())
                invalid.append(records[:,:,2:5])
                table.append(records)
        metrics=np.stack(table)
        results[task]=dict(hit=metrics[:,:,:,0]>0,indices=index)
    units={t:aggregate(results,[t]) for t in names}
    combined={name:aggregate(results,group) for name,group in
              [("all",names),("new",tested),("seen",TASKS)]}
    report=dict(episodes=len(names)*len(SCENES),source_count=len(design),ticks=ticks,
       replay_count=len(names)*len(SCENES)*len(CASES)*len(COMMON),
       adverse_counts=(np.stack(invalid)>0).sum((0,1,2)).tolist(),groups=combined,tasks=units)
    (out/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    fields=list(index)
    with (out/"by_task.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["task","excluded_from_training","nominal_of_16","sensitive_of_64",
                     "oracle_of_64",*fields])
        for t in names:
            z=units[t]
            w.writerow([t,t in tested,z["nominal"],z["sensitive"],z["possible"],
                        *[z["by_method"][k]["success"] for k in fields]])
    print("New tasks",combined["new"])
    print("Cases with changes",[(t,z["sensitive"]) for t,z in units.items() if z["sensitive"]])
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("suite",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    analyze(a.root,a.suite,a.out)
