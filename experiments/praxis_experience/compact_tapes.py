"""Verify the H100 archive once and retain exact simulator inputs for branching.

Keep all proposed commands, the original cut length and the measured trajectory.
Matching the SHA-256 over each complete call verifies that the action stream,
joint coordinates and reference velocities match the prior replay audit.
"""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import hashlib
from pathlib import Path
import shutil
import numpy as np


def tape(job):
    archive,desc,folder=job
    source=archive/desc["name"]
    final=folder/(desc["name"]+".npz")
    if final.exists():return final.name,"cached"
    if shutil.disk_usage(folder).free<3*1024**3:raise OSError("Shared project reserve")
    assert desc["passed"] and desc["maximum_error"]==0.
    met=json.loads((source/"summary.json").read_text())
    assert met["task"]==desc["task"] and str(met["job_id"])==desc["job"]
    assert met["scene_seed"]==desc["scene"] and met["object_names"]==desc["names"]
    data={k:[] for k in ("pose","grip","seed","start","length","proposed","hand","finger",
                            "qpos","qvel","object_xyz","rotation")}
    tick=0
    old=None
    sha=hashlib.sha256()
    for k in range(desc["calls"]):
        with np.load(source/f"call_{k:03d}.npz",allow_pickle=False) as f:
            rows=f["executed_row"]
            n=len(rows)
            np.testing.assert_array_equal(rows,np.arange(n))
            np.testing.assert_array_equal(f["observed_tick"],tick+np.arange(n+1))
            pose=f["proposed_pose"];grip=f["proposed_grip"]
            assert len(pose)==len(grip) and 0<n<=len(pose)
            state={name:f[file] for name,file in [("qpos","qpos"),("qvel","qvel"),
               ("object_xyz","object_xyz"),("rotation","object_quat_wxyz"),
               ("hand","observed_pose"),("finger","observed_grip")]}
            for arr in (pose,grip,state["qpos"],state["qvel"]):
                sha.update(np.ascontiguousarray(arr).tobytes())
            for name,arr in state.items():
                assert len(arr)==n+1
                if old is not None:np.testing.assert_array_equal(old[name][-1],arr[0])
                data[name].append(arr if old is None else arr[1:])
            old=state
            data["seed"].append(int(f["seed"]))
            data["start"].append(tick)
            data["length"].append(n)
            data["proposed"].append(len(pose))
            data["pose"].append(pose)
            data["grip"].append(grip)
            tick+=n
    arrays={k:np.concatenate(v) if np.ndim(v[0]) else np.asarray(v) for k,v in data.items()}
    assert all(np.isfinite(v).all() for v in arrays.values())
    assert sha.hexdigest()==desc["digest"] and tick==desc["ticks"]
    assert tick+1==len(arrays["hand"]) and len(arrays["start"])==desc["calls"]
    assert (arrays["proposed"][:-1]==arrays["length"][:-1]).all()
    with final.with_suffix(".partial").open("wb") as f:
        np.savez_compressed(f,**arrays,original_sha=sha.hexdigest(),info=json.dumps(desc),
            prompt=met["prompt"],code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    final.with_suffix(".partial").replace(final)
    return final.name,tick


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("folder",type=Path)
    ap.add_argument("--workers",type=int,default=5)
    a=ap.parse_args()
    source=a.root/"runs"/"option-b-capture-v2"
    audit=json.loads((a.root/"runs"/"praxis-audit-14498238"/"audit.json").read_text())
    assert len(audit["episodes"])==88
    a.folder.mkdir(exist_ok=True,parents=True)
    jobs=[(source,x,a.folder) for x in audit["episodes"]]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for i,x in enumerate(pool.map(tape,jobs),1):
            print(i,*x,flush=True)
    print("Verified",len(jobs),"tapes",flush=True)


if __name__=="__main__":main()
