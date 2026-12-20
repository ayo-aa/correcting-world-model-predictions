"""Collect a new, independent task panel for the comparison of action critics."""
from pathlib import Path
import argparse
import json
import os
import shutil
import time

import numpy as np

from contact_scenes import SETTINGS_SHA, GROUPS, filename, record, sha


def plan():
    for name,start in (("lift_cube",51000),("cube_in_tray",51100)):
        for j in range(12):
            yield "calibrate",name,start+j
    for i,name in enumerate(GROUPS["bowl"]+GROUPS["stack"]):
        for j in range(12):
            yield "fresh",name,52000+100*i+j


def run(root,folder):
    import torch
    import praxis_device as device
    import cpu_praxis as cpu
    from placement_loop import environment
    from praxis_sim import gl
    gl.prepare(backend="egl",cache_dir=Path(os.environ["XDG_CACHE_HOME"]))
    assert Path(folder).name==folder
    torch.set_num_threads(1)
    torch.manual_seed(81792)
    device.verify()
    code={k:sha(Path(__file__).with_name(k)) for k in
          ("critic_scenes.py","contact_scenes.py","response_design.py","closed_loop.py",
           "praxis_device.py","placement_loop.py","CONTACT_TRANSFER.md","CONTACT_EVALUATION.md")}
    settings=root/"runs/option-b-capture-v2/settings.json"
    assert sha(settings)==SETTINGS_SHA
    cfg=json.loads(settings.read_text())["config"]
    job=os.environ["SLURM_JOB_ID"]
    end=int(os.environ["SLURM_JOB_END_TIME"])
    dest=root/"runs"/folder
    dest.mkdir(exist_ok=True)
    todo=list(plan())
    assert len(todo)==len(set(r[2] for r in todo))==132
    inputs=[]
    with environment(cfg,"lift_cube") as sim:
        o=sim.reset(50999)
        cpu.log("Renderer",sim.cameras.renderer,o.exterior.shape)
        assert np.std(o.exterior)>1. and np.std(o.wrist)>1.
    with torch.inference_mode():
        pipe,_=device.load(root)
        for role,task in dict.fromkeys((i,t) for i,t,_ in todo):
            with environment(cfg,task) as sim:
                for r,t,scene in todo:
                    if t!=task or role!=r:
                        continue
                    file=dest/filename(r,t,scene)
                    if file.exists():
                        with np.load(file,allow_pickle=False) as z:
                            m=json.loads(str(z["metadata"]))
                        assert (m["role"],m["scene"],m["task"],m["code"])==(r,scene,t,code)
                    else:
                        if time.time()>end-85:
                            raise TimeoutError(f"Resume from {file.name}")
                        assert shutil.disk_usage(root).free>12*1024**3
                        n=record(sim,pipe,r,t,scene,file,code,job)
                        cpu.log("Complete",scene,t,n)
                    inputs.append(dict(file=file.name,sha=sha(file),role=r,task=t,scene=scene))
    assert len(inputs)==len(todo)
    with (dest/"complete.json").open("x") as f:
        json.dump(dict(settings=SETTINGS_SHA,code=code,rows=inputs),f,indent=2)
    cpu.log("Finished",len(inputs))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("folder")
    run(**vars(p.parse_args()))
