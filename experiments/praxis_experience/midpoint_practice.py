"""Compare alternative exposure rules and measurement controls on matched tests."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from loop_plan import sha
from reliability_ranking import group_matrix,report
from stereo_score import plan

EXPERIMENTS = {"image":"midpoint-results","spatial":"stereo"}
PRACTICE = ("random-0","native-0","random-1","exact-0")


def read(path,kind,identifiers):
    with np.load(path,allow_pickle=False) as f:
        d = {k:f[k] for k in ("task","scene","call","cell")}
        if identifiers is not None:
            for k,z in d.items():
                np.testing.assert_array_equal(identifiers[k],z)
        outputs = tuple(f["outcomes" if kind=="image" else "metrics"])
        names = tuple(f["methods"])
        banks = {level:f[level+"scores" if kind=="image" else level] for level in ("large","small")}
        for level,table in banks.items():
            if table.shape!=(5,len(names),len(d["task"]),len(outputs)) or not np.isfinite(table).all():
                raise ValueError("Unbalanced comparison")
    return d,outputs,names,banks


def calc(a,b,outputs,w,interval):
    z = a-b
    unit = np.einsum("ui,sim->sum",w,z)
    paired = report(unit.mean(0),interval)
    mean = unit.mean(1)
    return dict(zip(outputs,paired,strict=True)),dict(zip(outputs,mean.T.tolist(),strict=True))


def run(root,phase):
    spec = plan(root)
    out = dict(protocol=spec,phase=phase,inputs={},code=sha(__file__))
    ids = None
    for kind,folder in EXPERIMENTS.items():
        summary = {}
        for v in PRACTICE:
            if kind=="image" and v=="exact-0":
                continue
            path = root/folder/(phase+"-"+v+".npz")
            ids,metrics,names,banks = read(path,kind,ids)
            out["inputs"][kind+"/"+v] = sha(path)
            if v=="random-0":
                units,w = group_matrix(ids["task"],ids["scene"],ids["task"] if phase=="held" else ids["scene"])
                out["units"] = units.tolist()
                base = banks
                methods = names
                keys = metrics
                continue
            if methods!=names or keys!=metrics:
                raise ValueError("Different comparisons")
            item = {}
            for level,z in banks.items():
                item[level] = {}
                for i,name in enumerate(names):
                    r,seed = calc(base[level][:,i],z[:,i],keys,w,phase in ("eval","held"))
                    item[level][name] = dict(estimate=r,by_seed=seed)
                    if name in ("current","history","observed"):
                        metric = "teacher" if kind=="spatial" else "goal_mm"
                        print(kind,v,level,name,np.round(r["effect"],4),np.round(r[metric],4),flush=True)
            summary[v] = item
        out[kind] = summary
    path = root/"stereo"/("practice-"+phase+".json")
    path.write_text(json.dumps(out,allow_nan=False,indent=1)+"\n")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("phase",choices=("eval","held"))
    a = p.parse_args()
    run(a.root,a.phase)
