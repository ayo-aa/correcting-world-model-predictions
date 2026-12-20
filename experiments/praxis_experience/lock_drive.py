"""Seal the response estimates and predictions before accessing development outcomes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from collect_response import sha
from drive_sensor import Proposals, read, load, predict, check
from drive_evidence import (scales, choose_fixed, sample_scores, constants, evidence, SEED,
                            REPS, accuracy)
from drive_outcomes import load_trials, fixed_choice
from drive_unseen import jobs
from opening_probe import menu

HERE=Path(__file__).resolve().parent
PROGRAMS = ("DRIVE_REUSE.md","DRIVE_ESTIMATION.md","drive_sensor.py","drive_evidence.py",
            "lock_drive.py","drive_unseen.py","opening_probe.py","drive_response.py",
            "drive_control.py","drive_trials.py","drive_forecast.py")


def proposals(runs,entries):
    """Use only the starting sensor history and the first unmodified command proposal."""
    parts = []
    for entry in entries:
        path = runs/entry["panel"]/entry["file"]
        check(sha(path)==entry["panel_sha"],"Original requests changed")
        with np.load(path,allow_pickle=False) as z:
            check(int(z["tick"][0])==21 and int(z["scene"])==entry["scene"],"Invalid starting time")
            history = z["past"][0].astype(float)
            before = z["prior_hand"][0].astype(float)
            request = menu(history,z["requested"][0,0])
            parts.append((history,before,request))
    return Proposals(*(np.stack(a) for a in zip(*parts,strict=True)))


def save(folder,name,values,info):
    with (folder/name).open("xb") as f:
        np.savez_compressed(f,**values)
    info["files"][name]=sha(folder/name)


def lock(runs,model,dest):
    torch.set_num_threads(1)
    panel = runs/"opening-probe-v1"
    group=load_trials([runs/f"drive-fit-{d}-v1" for d in (0,2,4)])
    fixed=fixed_choice(group)
    train=json.loads((model/"model.json").read_text())
    check(train["data"]==sha(panel/"complete.json") and train["program"]==sha(HERE/"drive_sensor.py")
          and train["steps"]==650 and train["measured"]=="ordinary","Expected the specified training run")
    info = dict(model=sha(model/"model.json"), source=train["data"], settings=group["hashes"],
                code={k:sha(HERE/k) for k in PROGRAMS},seed=SEED,draws=REPS,fixed=fixed,files={})
    models=load(model)
    fit,y,rows=read(panel,"fit")
    check(train["scenes"]==[r["scene"] for r in rows],"Training layouts changed")
    scale={k:scales(v,y) for k,v in predict(fit,*models).items()}
    info["sigma"]={k:v.tolist() for k,v in scale.items()}
    val,observed,_=read(panel,"select")
    pv=predict(val,*models)
    a,b=sample_scores(observed,pv["gru"],scale["gru"],SEED)
    pair,acc=choose_fixed(a,b)
    info.update(pair=pair, pair_accuracy=acc.tolist(),val_width_mm={
        k:float(85*np.abs(v[...,3]-observed[...,3]).mean()) for k,v in pv.items()})
    practice,measurements,sources=read(panel,"practice")
    check([r["task"] for r in sources]==["lift_cube"]*12+["cube_in_tray"]*12,"Source ordering changed")
    info["sources"]=[r["scene"] for r in sources]
    predictions=predict(practice,*models)
    assigned,protocol=jobs(runs)
    future=proposals(runs,assigned)
    info.update(targets=assigned,protocol=protocol)
    dest.mkdir(parents=True,exist_ok=False)
    save(dest,"forecasts.npz",predict(future,*models),info)
    for label in ("noisy","clean"):
        acts,observations=evidence(predictions,measurements,scale,pair,label=="clean")
        acts.update(constants(fixed))
        info[label]=dict(recognition=accuracy(acts),observations=observations)
        save(dest,label+".npz",acts,info)
    manifest=dest/"locked.json"
    manifest.write_text(json.dumps(info,indent=2,sort_keys=True)+"\n")
    print("Sealed",sha(manifest),"fixed",fixed,"pair",pair)
    return info


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("runs","model","dest"):
        p.add_argument(key,type=Path)
    lock(**vars(p.parse_args()))
