"""Reproduce paired task outcomes under the stored motor estimates and a delayed local fit."""
from __future__ import annotations
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import json
import numpy as np

from collect_response import sha
from joint_response import ZERO,require
from joint_gate import KEYS,branch
from joint_rollout import local
from joint_update import infer
from drive_trials import replay
from drive_followup import _base
import practice_data as data

HERE=Path(__file__).resolve().parent
MAIN="bf10cdfa698a2cc097332314afa69a1d85b1c1978583d12cc1b2bca848bdbffe"
FIRST="8c34e36e072e2471aefe5109161aa351893dcf53db0775df677e3cb771579117"
MEAS="507a8a162d13262267fce7ab033dd1128ad82e770eeef5fa51cc8af2537a3336"
FIELDS=("original","first","routine","deliberate","wait")
SCRIPTS=(*data.VERSIONS,"practice_roll.py","joint_update.py","joint_rollout.py",
         "joint_gate.py","joint_prefix.py","joint_mixture.py","drive_followup.py",
         "drive_trials.py","timing_replay.py","contact_panel.py")
NOISE_SEED=932413
PARTS=2


def estimates(folder):
    root=folder/"selective-readout-v1"
    d=json.loads((root/"complete.json").read_text())
    require(sha(root/"complete.json")==MAIN and sha(root/"estimates.npz")==d["reference"]
            and d["early"]==FIRST and d["measurements"]==MEAS and d["methods"]==list(FIELDS[:-1]),
            "Unrecognized practice choices")
    require(all(sha(HERE/k)==d["programs"][k] for k in data.VERSIONS),"Changed collector")
    with np.load(root/"estimates.npz",allow_pickle=False) as z:
        p=z["potential"]
        np.testing.assert_array_equal(np.where(z["ask"][:,:,None,None],p[:,3:4],p[:,1:2]),z["chosen"])
    require(p.shape==(2160,4,2,7) and not p[:,0].any() and np.isfinite(p).all(),"Invalid stored correction")
    return p


def delay(u,z):
    require(u.shape==z.shape==(2160,3,13,7),"Incomplete local sensing windows")
    noise=np.random.default_rng(NOISE_SEED).normal(0.,.001,z.shape)
    noise[:,:,0]=0.
    params=infer(u.reshape(-1,13,7),(z+noise).reshape(-1,13,7),np.zeros((2160*3,12,7)),
                 noise=.001,nodes=321)
    return params.reshape(2160,3,2,7)


def protocol(part):
    return dict(format="practice-replay-v1",part=part,total=PARTS,source=MAIN,measurements=MEAS,
                keys=list(KEYS),methods=list(FIELDS),noise=NOISE_SEED,
                programs={name:sha(HERE/name) for name in SCRIPTS})


def worker(job):
    from praxis_sim.config import SimConfig,from_dict
    from praxis_sim.env import SimEnv
    cfg,root,out,entry,idx,motors,est,commands,observed=job
    source=root/data.panel.SOURCE/entry["file"]
    panel=root/"contact-fresh-a6-v1"/entry["file"]
    path=out/entry["file"]
    meta,u,q,v,z=replay._inputs(source,panel)
    require(meta["scene"]==entry["scene"] and meta["task"]==entry["task"] and meta["role"]=="fresh"
            and sha(source)==entry["sha"],"Unexpected target layout")
    if path.exists():
        with np.load(path,allow_pickle=False) as f:
            np.testing.assert_array_equal(f["index"],idx)
            np.testing.assert_array_equal(f["estimates"],est)
    else:
        c=from_dict(SimConfig,cfg)
        c.task.name=meta["task"]
        c.scene.assets_dir=os.environ["PRAXIS_SIM_CACHE"]
        spec=c.env_config()
        spec.render=False
        values=np.full((len(idx),len(FIELDS),len(KEYS)),np.nan)
        with SimEnv(spec) as env:
            base=_base(env,meta,u,q,v,z,None)
            nominal=branch(env,base,ZERO,exact=True)[0]
            for i,truth in enumerate(motors):
                for j,key in enumerate(FIELDS):
                    theta=est[i,j]
                    cb=local(theta,commands[i],observed[i]) if key=="wait" else None
                    metric,trace=branch(env,base,truth,theta,policy=cb)
                    np.testing.assert_array_equal(trace[:12,1],commands[i,1:])
                    if key in ("original","wait"):
                        np.testing.assert_array_equal(trace[:12,4],observed[i,1:])
                        require(not trace[:12,2].any(),"Premature correction")
                    if key=="original" and not truth.any():
                        np.testing.assert_array_equal(nominal,metric)
                    edits=-theta[0]+theta[1]*1.5*(trace[:,1]-trace[:,0])
                    if key=="wait":
                        edits[:12]=0.
                    np.testing.assert_allclose(trace[:,2],edits.clip(-.12,.12),rtol=0,atol=1.e-14)
                    values[i,j]=metric
        require(np.isfinite(values).all(),"Missing outcomes")
        temp=path.with_suffix(".partial")
        with temp.open("wb") as f:
            np.savez_compressed(f,scene=entry["scene"],task=entry["task"],index=idx,
                                values=values,nominal=nominal,estimates=est)
        temp.replace(path)
    print(entry["scene"],len(idx)*len(FIELDS),flush=True)
    return dict(scene=entry["scene"],task=entry["task"],file=source.name,sha=sha(path),
                source=sha(source),panel=sha(panel),executions=len(idx)*len(FIELDS))


def prepare(root,store):
    require(sha(root/"selective-evaluation-v1/complete.json")==MEAS
            and sha(root/"contact-fresh-a6-v1/complete.json")==data.panel.PANEL,"Changed evaluation data")
    theta=estimates(store)
    u,z,_=data.load(root,"evaluation",[3,4,5])
    late=delay(u,z)
    return theta,u,z,late


def run(runs,out,part,workers):
    from critic_rollouts import output_lock,write_json
    require(0<=part<PARTS and not os.environ.get("SLURM_JOB_GPUS")
            and 0<workers<=int(os.environ["SLURM_CPUS_PER_TASK"]),"Use a CPU allocation")
    settings=runs/"option-b-capture-v2/settings.json"
    require(sha(settings)==data.SETTINGS_SHA,"Unexpected simulator settings")
    cfg=json.loads(settings.read_text())["config"]
    p,u,z,late=prepare(runs,runs)
    d,entries=data.plan(runs,"evaluation")
    jobs=[]
    for row,ids in entries:
        if row["role"]!="fresh":
            continue
        target=d["schedule"][tuple(ids.T)]
        require(len(ids)==60 and len(set(target))==1,"Invalid assignment")
        if target[0]%PARTS!=part:
            continue
        idx=ids-[0,3]
        a,b=idx.T
        est=np.concatenate((p[a],late[a,b,None]),axis=1)
        jobs.append((cfg,runs,out,row,idx,d["arm"][a],est,u[a,b],z[a,b]))
    require(len(jobs)==108//PARTS,"Wrong number of scenes")
    with output_lock(out):
        manifest=out/"plan.json"
        plan=protocol(part)
        if manifest.exists():
            require(json.loads(manifest.read_text())==plan and not (out/"complete.json").exists(),
                    "Changed or completed replay")
        else:
            require(not any(out.glob("*.npz")),"Unrecognized files")
            write_json(manifest,plan)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows=list(pool.map(worker,jobs))
        require(all(sha(out/r["file"])==r["sha"] for r in rows) and
                sum(r["executions"] for r in rows)==32400//PARTS,"Incomplete simulation")
        write_json(out/"complete.json",dict(**plan,rows=rows,job=os.environ["SLURM_JOB_ID"]))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("runs",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--part",type=int,required=True)
    p.add_argument("--workers",type=int,required=True)
    run(**vars(p.parse_args()))
