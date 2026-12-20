"""Time repeat CPU policy calls after verifying and staging all Praxis weights."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np

import cpu_praxis as cpu
from loop_plan import SETTINGS_SHA, sha
from sequential_weights import stage


def device_inputs(archive, name):
    scene = archive/(name+"-2000")
    meta = json.loads((scene/"summary.json").read_text())
    with np.load(scene/"call_000.npz",allow_pickle=False) as f:
        obs = cpu.observation(f["observed_canvas"][:1],f["observed_pose"][:1],f["observed_grip"][:1])
        return meta,obs,int(f["seed"]),f["proposed_pose"],f["proposed_grip"]


def run(root, threads):
    import torch
    from praxis import single_arm
    archive = root/"runs/option-b-capture-v2"
    cfg = archive/"settings.json"
    assert sha(cfg)==SETTINGS_SHA
    spec = json.loads(cfg.read_text())["config"]
    out = root/"runs"/("praxis-cpu-warm-"+os.environ["SLURM_JOB_ID"])
    out.mkdir(exist_ok=False)
    assert not torch.cuda.is_available() and max(threads)<=len(os.sched_getaffinity(0))
    timers = []
    with cpu.reference(), torch.inference_mode():
        with stage(root/"models/praxis-1-droid"):
            pipe = cpu.load(root,spec)
        first = None
        for i,n in enumerate(threads):
            torch.set_num_threads(n)
            meta,obs,seed,y,g = device_inputs(archive,"peg_in_hole_6mm")
            session = pipe.session(prompt=meta["prompt"],seed=seed,max_context_chunks=1,
                             control_mode="droid_impedance",exec_horizon=24,skip_last_video=True)
            session.overlap_expert = session.pair_cfg = False
            start = time.monotonic()
            result = session.step(obs)
            seconds = time.monotonic()-start
            pose,grip = single_arm.wire_to_arrays(result.commands)
            assert result.seed==seed and pose.shape==y.shape and grip.shape==g.shape
            assert np.isfinite(pose).all() and np.isfinite(grip).all()
            if first is None:
                first = (pose,grip)
            same = np.array_equal(pose,first[0]) and np.array_equal(grip,first[1])
            z = dict(index=i,threads=n,seconds=seconds,exact=bool(same),
                     vs_h100_mm=float(np.linalg.norm(pose[:,:3]-y[:,:3],axis=1).mean()*1000),
                     grip_mae=float(np.abs(grip-g).mean()),
                     vs_first_mm=float(np.linalg.norm(pose[:,:3]-first[0][:,:3],axis=1).mean()*1000))
            cpu.log("Call",z)
            timers.append(z)
            np.savez_compressed(out/f"call-{i}.npz",pose=pose,grip=grip,reference=y,reference_grip=g)
    data=dict(settings=SETTINGS_SHA, times=timers, job=os.environ["SLURM_JOB_ID"], programs={
              name:sha(Path(__file__).with_name(name)) for name in (
              "cpu_warm.py","sequential_weights.py","loop_plan.py","cpu_praxis.py")})
    with (out/"complete.json").open("x") as stream:
        json.dump(data,stream,indent=2,allow_nan=False)
        stream.write("\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--threads",nargs="+",type=int,default=[40,40,16,8,4,40])
    args=parser.parse_args()
    assert min(args.threads)>0 and max(args.threads)<=int(os.environ["SLURM_CPUS_PER_TASK"])
    with tempfile.TemporaryDirectory(prefix="praxis-cpu-warm-",dir="/tmp") as scratch:
        cpu.configure(Path(scratch),max(args.threads))
        cpu.validate()
        run(args.root,args.threads)
