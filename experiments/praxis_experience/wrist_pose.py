"""Recover observed wrist poses at the same camera exposures as the earlier replay.

The two camera transforms are calculated from the hand measurement. The
evaluator checks both against MuJoCo extrinsics at each exposure before
publishing the hand observations used for triangulation. Only training
recordings use these supplementary readings.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import shutil
import time
import numpy as np

from midpoint_sensors import capture, protocol, sha
from partial_execution import SETTINGS_SHA
from sensor_geometry import cameras


def sensor(env,renderer):
    if env.cameras is not None:
        raise ValueError("Use the verified images from the camera job")
    obs = env.observe()
    pose = np.r_[obs.ee_pose.astype(float),np.float64(obs.grip)]
    ids = [env.model.camera(c).id for c in ("exterior","wrist")]
    origins,axes = cameras(pose)
    dp = np.max(abs(env.data.cam_xpos[ids]-origins))
    dr = np.max(abs(env.data.cam_xmat[ids].reshape(-1,3,3)-axes))
    if not (dp<1.e-6 and dr<1.e-6):
        raise ValueError("Camera calibration mismatch",dp,dr)
    return np.r_[pose,dp,dr]


def worker(args):
    from praxis_sim.config import SimConfig,from_dict
    from praxis_sim.env import SimEnv
    root,folder,setting,path,identity,large = args
    dest = folder/path.name
    if dest.exists():
        with np.load(dest,allow_pickle=False) as prior:
            if str(prior["protocol"])!=identity or str(prior["reference"])!=sha(path):
                raise ValueError("Different recording protocol")
        return dest.name,"cached"
    if shutil.disk_usage(folder).free<8*1024**3:
        raise OSError("Check available storage")
    src = root/"runs/experience-tapes-v1"/path.name
    with np.load(src,allow_pickle=False) as f,np.load(path,allow_pickle=False) as z:
        tape,ref = dict(f),dict(z)
    assert ref["verified"] and str(ref["source"])==sha(src) and str(ref["protocol"])==large
    info = json.loads(str(tape["info"]))
    assert info["split"]=="train"
    start = time.time()
    cfg = from_dict(SimConfig,setting)
    cfg.task.name = info["task"]
    cfg.scene.assets_dir = os.environ["PRAXIS_SIM_CACHE"]
    scene = cfg.env_config()
    scene.render = False
    with SimEnv(scene) as env:
        m = capture(env,None,ref,tape,read=sensor,encode=np.stack)
    readings = m["camera"]
    np.testing.assert_array_equal(readings[:,1:,:3],m["reached"][:,:,:3])
    np.testing.assert_array_equal(readings[:,1:,7],m["reached"][:,:,3])
    for j,delta in enumerate((0,6)):
        np.testing.assert_array_equal(readings[:,j,:7],tape["hand"][m["tick"]+delta])
        np.testing.assert_array_equal(readings[:,j,7],tape["finger"][m["tick"]+delta])
    job = os.environ["SLURM_JOB_ID"]
    tmp = dest.with_suffix("."+job+".partial")
    with tmp.open("xb") as a:
        np.savez_compressed(a,reference=sha(path),code=sha(__file__),calibration=sha(Path(__file__).with_name("sensor_geometry.py")),
                            protocol=identity,call=m["call"],tick=m["tick"],hand=readings[...,:8],
                            difference=readings[...,8:].max((0,1)),job=job)
    tmp.replace(dest)
    return dest.name, len(readings), np.max(readings[...,8:]),round(time.time()-start,2)


def main(root,folder,workers):
    settings = root/"runs/option-b-capture-v2/settings.json"
    if (sha(settings)!=SETTINGS_SHA or os.getenv("SLURM_JOB_GPUS")
            or not 1<=workers<=int(os.environ["SLURM_CPUS_PER_TASK"])):
        raise ValueError("Use the matching settings and a CPU allocation")
    cfg = json.loads(settings.read_text())["config"]
    identity,large = protocol(folder/"reference")
    files = sorted((root/"runs/experience-continuation-v1/archive").glob("*.npz"))
    files = [f for f in files if 2100<=int(f.stem.split("-")[-1])<2132]
    if len(files)!=64:
        raise ValueError("Require all training cases")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(worker,[(root,folder,cfg,p,identity,large) for p in files]):
            print(*row,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("workers",type=int)
    a = p.parse_args()
    main(a.root,a.out,a.workers)
