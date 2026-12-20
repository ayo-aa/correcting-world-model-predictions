"""Verify and score the separate sensor and controller predictions on development data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from collect_response import sha
from drive_sensor import check
from lock_drive import HERE, PROGRAMS, proposals
import drive_forecast as forecasts
import drive_outcomes as behavior
import drive_unseen as panel


def measured(runs,info):
    rows, spec = panel.jobs(runs)
    check(rows==info["targets"] and spec==info["protocol"],"Target schedule changed")
    path = runs/"drive-unseen-v1"
    report = json.loads((path/"complete.json").read_text())
    check(report["verified"] and spec==report["protocol"] and report["scenes"]==len(rows)==54
          and report["trials"]==3240, "Expected 54 verified opening trials with 60 branches per trial")
    inputs = proposals(runs,rows)
    y=[]
    for i,(r,s) in enumerate(zip(rows,report["rows"],strict=True)):
        file=path/r["file"]
        check(panel.record(file,r,spec)==s, "A sensor observation or provenance field changed")
        with np.load(file,allow_pickle=False) as z:
            for real,used in [(z["past"],inputs.past[i]),(z["prior_hand"],inputs.before[i]),
                              (z["requested"],inputs.request[i])]:
                # Stored panel history uses 32-bit floats. Final probe triangle is 64-bit.
                np.testing.assert_allclose(real,used,rtol=1.e-6,atol=1.e-7)
            y.append(z["hand"])
    return forecasts.opening_targets(np.stack(y)),sha(path/"complete.json")


def distributions(folder,info):
    for file in ("forecasts.npz","noisy.npz","clean.npz"):
        check(sha(folder/file)==info["files"][file],"Sealed input file changed")
        with np.load(folder/file,allow_pickle=False) as z:
            yield dict(z)


def run(runs,locked,dest,expected,draws=20000):
    check(__debug__ and sha(locked/"locked.json")==expected,"Lock digest mismatch, or assertions disabled")
    info=json.loads((locked/"locked.json").read_text())
    check(info["code"]=={k:sha(HERE/k) for k in PROGRAMS},"Method or proposal code changed")
    pred,noisy,clean=distributions(locked,info)
    y,mhash=measured(runs,info)
    trials=behavior.load_trials([runs/f"drive-test-{d}-v1" for d in (0,2,4)])
    tasks=[j["task"] for j in info["targets"]]
    check(set(zip(trials["scene"],trials["task"]))=={(r["scene"],r["task"]) for r in info["targets"]}
          and all(trials["role"]=="test"),"Unexpected set of layouts")
    np.testing.assert_array_equal(behavior.assignment_masks()["recombination"],forecasts.recombination())
    dest.mkdir(parents=True,exist_ok=False)
    record=dict(locked=expected,measurement=mhash,draws=draws,files={},fixed=info["fixed"],pair=info["pair"],
                code={k:sha(HERE/k) for k in ("score_drive.py","drive_outcomes.py")})
    for label,actions in (("noisy",noisy),("clean",clean)):
        for metric in ("behavior","prediction"):
            result=behavior.evaluate(trials,actions,draws=draws) if metric=="behavior" else (
                forecasts.evaluate(y,pred,actions,primary="combined",target_tasks=tasks,draws=draws))
            file=dest/f"{metric}-{label}.json"
            file.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n")
            record["files"][file.name]=sha(file)
            print(label,metric,record["files"][file.name],flush=True)
    (dest/"summary.json").write_text(json.dumps(record,indent=2,sort_keys=True)+"\n")
    return record


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("runs","locked","dest"):
        p.add_argument(key,type=Path)
    p.add_argument("--expected",required=True)
    run(**vars(p.parse_args()))
