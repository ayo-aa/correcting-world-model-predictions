"""Reconstruct both cameras for the two sets of planned continuations.

Steps 0, 3 and 9 are observed. Each subsequent branch is independently
restored and validated against its saved positions. Keep the view at tick
15 for the teacher goal and for every choice the forecaster can make.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
from unittest.mock import patch

import numpy as np
import continuation_views as views
import gentle_motion as gentle
from partial_execution import GRID, SETTINGS_SHA, freeze, sha
from software_views import prepare, simulation


def render(env, camera, source, ref, small, index, call):
    for key in ("tick", "call","task","scene","objects","initial","source"):
        np.testing.assert_array_equal(ref[key],small[key])
    np.testing.assert_array_equal(ref["positions"][:,0],small["positions"][:,0])
    np.testing.assert_array_equal(ref["actions"],GRID)
    np.testing.assert_array_equal(small["actions"],gentle.GRID)
    a = views.simulate(env,camera,ref,source,call,index)
    with patch.object(views,"GRID",gentle.GRID),patch.object(views,"schedule_after",gentle.schedule):
        b = views.simulate(env,camera,small,source,call,index)
    np.testing.assert_array_equal(a["before"],b["before"])
    np.testing.assert_array_equal(a["after"][0],b["after"][0])
    return dict(observed=a["before"],large=a["after"][:,0],small=b["after"][:,0])


def run(root, dest, cases):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    dest.mkdir(parents=True,exist_ok=True)
    protocol,_ = freeze(dest/"large")
    alternate,_ = gentle.freeze(dest/"small")
    settings = root/"runs/option-b-capture-v2/settings.json"
    assert sha(settings)==SETTINGS_SHA
    cfg = json.loads(settings.read_text())["config"]
    for case in cases:
        path = dest/(case+".npz")
        if path.exists():
            raise FileExistsError(path)
        if shutil.disk_usage(dest).free<10*1024**3:
            raise OSError("Check available storage")
        task, seed, k = case.split("-")
        n = int(seed)
        call = int(k)
        source,ref,index,before,action,original,_ = views.load(root,task,n,call,protocol)
        p = root/"runs/experience-small-v1/archive"/f"{task}-{seed}.npz"
        with np.load(p, allow_pickle=False) as a:
            assert a["verified"] and str(a["protocol"])==alternate
            small = dict(a)
        with simulation(cfg,task) as env:
            camera = env.cameras
            env.cameras = None
            try:
                result = render(env,camera,source,ref,small,index,call)
            finally:
                env.cameras = camera
        rgb = np.concatenate([result["observed"],result["large"][:1]],axis=0)
        drift = np.abs(rgb.astype(float)-original[:4]).mean((1,2,3))
        if drift.max()>3.:
            raise ValueError("Unexpected camera difference")
        temp = path.with_suffix(".partial")
        with temp.open("xb") as writer:
            np.savez_compressed(writer,**result,code=sha(__file__),verified=True,task=task,scene=n,call=call,
                                drift=drift,original=before,large_sha=action,small_sha=sha(p),
                                job=os.environ["SLURM_JOB_ID"])
        temp.replace(path)
        print(case,"camera drift",drift,"bytes",path.stat().st_size,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("cases",nargs="+")
    a = p.parse_args()
    threads = int(os.environ["SLURM_CPUS_PER_TASK"])
    if os.environ.get("SLURM_JOB_GPUS") or threads<2:
        raise ValueError("Use CPUs with a software renderer")
    with tempfile.TemporaryDirectory(prefix="comparison-",dir="/tmp") as folder:
        prepare(Path(folder),min(threads,4))
        run(a.root,a.dest,a.cases)
