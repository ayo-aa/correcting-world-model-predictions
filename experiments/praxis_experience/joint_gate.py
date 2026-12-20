"""Test the attainable improvement from informed arm servo compensation on training layouts."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import numpy as np

from joint_response import mechanics, controller, pilot, require, LABELS, ZERO
from drive_followup import _base
from drive_trials import SWITCH, HERE, sha, replay

KEYS=("success","confirmed","continuous","late_hit","hit","pinch_mm","object_mm","offset_mrad",
      "command_clipped","peak_edit_mrad","misses","off_table")


def branch(env,base,truth,estimate=ZERO,policy=None,exact=False):
    replay.reset_branch(env,base.record)
    replay.require(not env.task.status.success,"Pre-existing success needs an earlier start")
    plan=base.u[SWITCH:]
    stop=len(base.u)
    pos,xyz=[],[]
    hold=np.zeros(stop+16,bool)
    with mechanics(env.arm,truth),controller(env.arm,estimate,policy) as records:
        for t,cmd in enumerate(np.concatenate([plan,np.repeat(plan[-1:],15,0)]),SWITCH+1):
            obs=env.step(cmd[:12],float(cmd[12]))
            require(t==obs.tick,"Task clock lost alignment")
            hold[t]=env.task.condition(env.data,obs.grip)
            if t<=stop:
                if exact:
                    replay._match_state(env,obs,t,base.q,base.v)
                pos.append(env.arm.pinch())
                xyz.append(env.data.xpos[base.bodies].copy())
                if t==stop:
                    summary=env.summary()
                    if exact:
                        require(summary==base.summary,"The nominal episode changed")
    a,b,edits,before,observed,limited=(np.stack(v)[:len(plan)] for v in zip(*records,strict=True))
    assert len(records)==len(plan)+15
    np.testing.assert_array_equal(observed[:-1],before[1:])
    np.testing.assert_array_equal(a[1:],b[:-1])
    hit=summary["success_tick"]
    ok=bool(summary["success"])
    require(ok==(hit is not None) and not summary["bad_rows"],"Invalid task result")
    h=-1 if hit is None else int(hit)
    pinch=1000.*np.linalg.norm(np.stack(pos)-base.ref[0][SWITCH+1:,4:7],axis=-1).mean()
    obj=1000.*np.linalg.norm(np.stack(xyz)-base.ref[1][SWITCH+1:],axis=-1).mean()
    if exact:
        require(pinch==obj==0.,"Nominal pose differs")
    metrics=(ok,ok and hold[h+15],ok and hold[h:h+16].all(),
             (not ok) and bool(env.task.status.success),h,pinch,obj,1000.*np.abs(observed-b).mean(),
             limited.any(-1).mean(),1000.*np.abs(edits).max(),summary["ik_misses"],summary["object_off_table"])
    return np.array(metrics,dtype=float),np.stack([a,b,edits,before,observed],axis=1)


def worker(params):
    from praxis_sim.config import SimConfig,from_dict
    from praxis_sim.env import SimEnv
    cfg,source,panel,out=params
    meta,u,q,v,z=replay._inputs(source,panel)
    require(meta["role"] in ("fit","select"),"This pilot is reserved for training tasks")
    c=from_dict(SimConfig,cfg)
    c.task.name=meta["task"]
    c.scene.assets_dir=os.environ["PRAXIS_SIM_CACHE"]
    opts=c.env_config()
    opts.render=False
    values=[]
    with SimEnv(opts) as env:
        base=_base(env,meta,u,q,v,z,None)
        for i,p in enumerate(pilot()):
            a,trace=branch(env,base,p,exact=i==0)
            if i==0:
                nominal=trace
            b=a if i==0 else branch(env,base,p,p)[0]
            values.append([a,b])
    target=out/source.name
    row={k:meta[k] for k in ("scene","role","task")}
    with target.open("xb") as file:
        np.savez_compressed(file,**row,keys=KEYS,labels=LABELS,machines=pilot(),values=values,
                            nominal=nominal,source=sha(source),panel=sha(panel))
    print(meta["scene"],len(u),flush=True)
    return dict(row,file=target.name,sha=sha(target))


def run(runs,out,workers=12):
    require(not os.environ.get("SLURM_JOB_GPUS") and 0<workers<=int(os.environ["SLURM_CPUS_PER_TASK"]),
            "Use the requested number of CPU workers")
    settings=runs/"option-b-capture-v2/settings.json"
    require(sha(settings)==replay.SETTINGS_SHA,"Unexpected simulator configuration")
    cfg=json.loads(settings.read_text())["config"]
    jobs=replay._jobs(runs,runs/"contact-fit-v1")
    require(len(jobs)==136,"Incomplete training panel")
    out.mkdir(exist_ok=False)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=list(pool.map(worker,[(cfg,s,p,out) for s,p in jobs]))
    require(all(sha(out/r["file"])==r["sha"] for r in rows),"Incomplete branch output")
    code={k:sha(HERE/k) for k in ("joint_response.py","joint_gate.py","drive_followup.py",
          "drive_trials.py","timing_replay.py","contact_panel.py","collect_response.py","grip_replay.py")}
    result=dict(rows=rows,machines=pilot().tolist(),labels=LABELS,fields=KEYS,settings=sha(settings),
                code=code,job=os.environ.get("SLURM_JOB_ID"),branches=17*len(rows),switch=SWITCH)
    (out/"complete.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("runs","out"):
        p.add_argument(name,type=Path)
    p.add_argument("--workers",type=int,default=12)
    run(**vars(p.parse_args()))
