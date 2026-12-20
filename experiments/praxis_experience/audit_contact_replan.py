"""CPU-only reproduction of each branch with a new native continuation."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import numpy as np

from collect_response import names_for, contacts, sensors, sha, SETTINGS_SHA
from contact_replan import setup, check, versions, CELLS
from contact_panel import LEVELS, H


def replay(sim,m,d,file):
    trigger=m["shift"]
    ids=[sim.model.body(n).id for n in names_for(sim)]
    geom={sim.model.geom(k).id:i for i,k in enumerate(names_for(sim))}
    pads={int(g):(1 if "left" in name else 2) for g,name in sim.task._pad_ids.items()}
    fingers=sorted(pads)
    base=sim.model.geom_friction[fingers,0].copy()
    obs=sim.reset(m["scene"])
    assert sim.max_ticks==m["deadline"] and sim.prompt==m["prompt"]
    count=0
    try:
        for i in range(len(d["physical"])+1):
            assert np.array_equal(d["qpos"][i],sim.data.qpos)
            assert np.array_equal(d["qvel"][i],sim.data.qvel)
            hand,x=sensors(sim,obs,ids)
            assert np.array_equal(d["hand"][i],hand)
            assert np.array_equal(d["position"][i],x)
            assert d["conditions"][i]==sim.task.condition(sim.data,obs.grip)
            c,n=contacts(sim,pads,geom)
            if i:
                count+=n
            assert np.array_equal(d["touch"][i],c)
            if i==trigger:
                sim.model.geom_friction[fingers,0]=base*LEVELS[m["level"]]
            if i<len(d["physical"]):
                u=d["physical"][i]
                obs=sim.step(u[:12],float(u[12]))
        assert sim.summary()==m["summary"]
        assert count==m["contact_checks"]
        with np.load(file,allow_pickle=False) as z:
            selection=np.flatnonzero(z["tick"]==trigger)
            assert len(selection)==1
            j=(selection[0],m["level"],m["action"])
            span=slice(trigger+1,trigger+H+1)
            for name,k in (("hand","hand"),("position","obj"),("touch","touch")):
                np.testing.assert_array_equal(d[name][span].astype(z[k].dtype),z[k][j])
            hit=m["summary"]["success_tick"]
            assert bool(z["flags"][j][0])==(hit is not None and hit<=trigger+H)
    finally:
        sim.model.geom_friction[fingers,0]=base


def verify_scene(args):
    from praxis_sim.config import SimConfig,from_dict
    from praxis_sim.env import SimEnv
    cfg,source,panel,data,ref,folder,protocol=args
    parent,z,trigger=setup(source,panel,ref)
    assert trigger==data["tick"] and parent["task"]==data["task"] and parent["scene"]==data["scene"]
    if trigger is None:
        assert not data["paths"]
        return data
    config=from_dict(SimConfig,cfg)
    config.task.name=data["task"]
    config.scene.assets_dir=os.environ["PRAXIS_SIM_CACHE"]
    spec=config.env_config()
    spec.render=False
    verified=[]
    with SimEnv(spec) as env:
        for item,(level,action) in zip(data["paths"],CELLS,strict=True):
            file=folder/item["file"]
            assert sha(file)==item["sha"]
            with np.load(file,allow_pickle=False) as raw:
                meta=json.loads(str(raw["metadata"]))
                d={k:raw[k] for k in raw.files if k!="metadata"}
            assert meta["protocol"]==protocol
            baseline=check(meta,d,parent,z,trigger,level,action)
            assert dict(**baseline,file=file.name,sha=item["sha"])==item
            replay(env,meta,d,panel/ref["file"])
            verified.append(item)
    print(data["scene"],len(verified),sum(r["steps"] for r in verified),flush=True)
    return data


def run(root,case,dest,workers):
    assert not os.environ.get("SLURM_JOB_GPUS")
    assert workers<=int(os.environ.get("SLURM_CPUS_PER_TASK",workers))
    raw=json.loads((case/"complete.json").read_text())
    source,panel=root/"contact-scenes-v1",root/"contact-test-v1"
    protocol=json.loads(raw["protocol"])
    assert protocol["version"]==versions()
    assert protocol["panel"]==sha(panel/"complete.json")
    cfgpath=root/"option-b-capture-v2/settings.json"
    assert sha(cfgpath)==SETTINGS_SHA
    cfg=json.loads(cfgpath.read_text())["config"]
    lookup={r["file"]:r for r in json.loads((panel/"complete.json").read_text())["rows"]}
    assert len(lookup)==54 and len(raw["rows"])==27
    jobs=[(cfg,source,panel,row,lookup[row["source"]],case,raw["protocol"]) for row in raw["rows"]]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results=list(pool.map(verify_scene,jobs))
    assert results==raw["rows"]
    data=dict(protocol=protocol,rows=results,program=sha(Path(__file__)),
              source=sha(case/"complete.json"),job=os.environ.get("SLURM_JOB_ID"))
    dest.mkdir(exist_ok=False)
    (dest/"complete.json").write_text(json.dumps(data,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("root","case","dest"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--workers",type=int,default=9)
    run(**vars(parser.parse_args()))
