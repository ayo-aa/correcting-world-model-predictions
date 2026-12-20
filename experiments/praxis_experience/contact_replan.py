"""One grip decision followed by fresh, branch-specific native proposals."""
from __future__ import annotations

from itertools import product
from pathlib import Path
import argparse
import json
import os
import shutil
import time

import numpy as np
from contact_panel import intervene, LABELS, LEVELS, sha, SETTINGS_SHA
from contact_scenes import plan
from contact_tape import first_probe
from response_design import HORIZON as H, HISTORY, MAX_OBJECTS as K

CELLS = tuple(product((1,2),range(len(LABELS))))


def setup(source,panel,row):
    """Choose the gate with current geometry and the next planned commands only."""
    path = source/row["file"]
    assert sha(panel/path.name)==row["sha"]
    with np.load(path,allow_pickle=False) as p:
        meta = json.loads(str(p["metadata"]))
        original = {k:p[k] for k in ("original","qpos","qvel","latent","images","inputs","steps")}
    with np.load(panel/path.name,allow_pickle=False) as z:
        assert str(z["source"])==sha(path) and meta["role"]=="test"
        assert int(z["scene"])==meta["scene"] and str(z["task"])==meta["task"]
        assert tuple(z["settings"])==LEVELS and tuple(z["menu"])==LABELS
        ticks,done,h,pos,u = (z[k] for k in ("tick","already","prior_hand","prior_obj","requested"))
    assert ticks.tolist()==list(range(21,len(original["original"])-H+1,H))
    trigger = None
    for i,t in enumerate(ticks):
        if done[i]:
            break
        if first_probe(t,False,h[i,-1],pos[i,-1],u[i,0]):
            trigger = int(t)
            break
    return meta,original,trigger


def seed_memo(d,trigger):
    from closed_loop import array_hash
    prior = ""
    memo = {}
    for i,(t,n,depth,seed) in enumerate(d["steps"]):
        if t>trigger:
            break
        prior = array_hash(prior,str(d["inputs"][i]))
        if n==(24 if depth else 21):
            memo[prior]=(d["latent"][i].copy(),d["original"][t:t+n].copy())
    return memo


class Trial:
    """Apply a prescribed factor and grip command at one externally chosen tick."""
    def __init__(self,env,start,level,action):
        self.env,self.start,self.level,self.action = env,start,level,action
        self.used = False

    def select(self,label,memory,goal,request,original,issued,hand,pos,size):
        choice=0
        commands=request.copy()
        if len(issued)==self.start:
            assert not self.used
            self.used=True
            ids=sorted(self.env.task._pad_ids)
            self.env.model.geom_friction[ids,0]*=LEVELS[self.level]
            menu=intervene(np.asarray(issued[-HISTORY:]),request)
            choice=self.action
            commands=menu[choice]
        # No prediction or goal score participates in this intervention.
        return commands,choice,np.zeros(4,dtype=bool),np.zeros((4,H,K,4),np.float32)


def check(meta,d,parent,z,trigger,level,action):
    assert meta["scene"]==parent["scene"] and meta["initial"]==parent["initial"]
    assert meta["prompt"]==parent["prompt"] and meta["seed"]==parent["seed"]
    assert (meta["shift"],meta["level"],meta["action"])==(trigger,level,action)
    end=trigger+H
    assert len(d["physical"])>=end
    np.testing.assert_array_equal(d["original"][:end],z["original"][:end])
    np.testing.assert_array_equal(d["qpos"][:trigger+1],z["qpos"][:trigger+1])
    np.testing.assert_array_equal(d["qvel"][:trigger+1],z["qvel"][:trigger+1])
    prefix=2+(trigger-21)//24
    for key in ("images","latent"):
        np.testing.assert_array_equal(d[key][:prefix],z[key][:prefix])
    expected=d["original"].copy()
    expected[trigger:end]=intervene(z["original"][trigger-HISTORY:trigger],
                                     z["original"][trigger:end])[action]
    np.testing.assert_array_equal(expected,d["physical"])
    np.testing.assert_array_equal(expected,d["issued"])
    hit=meta["summary"]["success_tick"]
    assert hit is None or hit>trigger
    assert len(expected)==min(meta["deadline"],hit+15 if hit else meta["deadline"])
    assert meta["retained"]==(bool(d["conditions"][hit+15]) if hit and hit+15<=len(expected) else None)
    return dict(level=level,action=action,hit=hit,retained=meta["retained"],
                steps=len(expected),contact_checks=meta["contact_checks"])


def versions():
    files=("contact_replan.py","contact_panel.py","contact_tape.py","contact_scenes.py",
           "CONTACT_HORIZON.md","CONTACT_PROBE.md","placement_loop.py","praxis_device.py",
           "response_design.py","closed_loop.py","collect_response.py","placement_goal.py")
    return {k:sha(Path(__file__).with_name(k)) for k in files}


def run(root,part,out):
    import torch
    from praxis_sim import gl
    import praxis_device as device
    import cpu_praxis as cpu
    from closed_loop import atomic
    from placement_loop import environment,episode

    torch.set_num_threads(1)
    torch.manual_seed(81792)
    gl.prepare(backend="egl",cache_dir=Path(os.environ["XDG_CACHE_HOME"]))
    device.verify()
    runs=root/"runs"
    source,panel=runs/"contact-scenes-v1",runs/"contact-test-v1"
    spec=json.loads((panel/"complete.json").read_text())
    assert spec["paths"]==sha(source/"complete.json") and spec["roles"]==["test"]
    assert spec["program"]==sha(Path(__file__).with_name("contact_panel.py"))
    assert spec["settings"]==SETTINGS_SHA
    code=versions()
    protocol=json.dumps(dict(panel=sha(panel/"complete.json"),part=part,version=code),sort_keys=True)
    assert part in (0,1) and Path(out).name==out
    dest=runs/out
    dest.mkdir(exist_ok=True)
    stop=int(os.environ["SLURM_JOB_END_TIME"])-75
    settings=runs/"option-b-capture-v2/settings.json"
    assert sha(settings)==SETTINGS_SHA
    cfg=json.loads(settings.read_text())["config"]
    order=[(task,scene) for role,task,scene in plan() if role=="test"]
    assert len(order)==len(spec["rows"])==54
    tasks=list(dict.fromkeys(t for t,n in order))
    by_file={r["file"]:r for r in spec["rows"]}
    rows=[]
    from contact_scenes import filename
    with environment(cfg,"block_in_bowl") as env:
        obs=env.reset(43999)
        assert np.std(obs.exterior)>1. and np.std(obs.wrist)>1.
    with torch.inference_mode():
        pipe,_=device.load(root)
        for task in tasks:
            with environment(cfg,task) as env:
                for t,n in order[part::2]:
                    if task!=t:
                        continue
                    name=filename("test",t,n)
                    m,d,tick=setup(source,panel,by_file[name])
                    assert (t,n)==(m["task"],m["scene"])
                    row=dict(task=t,scene=n,source=name,tick=tick,paths=[])
                    rows.append(row)
                    if tick is None:
                        cpu.log("Skipped",n,t,"no trigger")
                        continue
                    memo=seed_memo(d,tick)
                    for level,action in CELLS:
                        f=dest/f"{n}-{level}-{action}.npz"
                        if f.exists():
                            with np.load(f,allow_pickle=False) as load:
                                meta=json.loads(str(load["metadata"]))
                                data={k:load[k] for k in load.files if k!="metadata"}
                        else:
                            if time.time()>stop:
                                raise TimeoutError(f"Resume with the same release from {f.name}")
                            assert shutil.disk_usage(dest).free>10*1024**3
                            chooser=Trial(env,tick,level,action)
                            # Zero delay, with the friction switch inside the one-time intervention.
                            meta,data=episode(env,n,LABELS[action],0,chooser,None,pipe,memo,protocol)
                            assert chooser.used
                            meta.update(shift=tick,level=level,action=action,world=level+2,
                                        settings=[0,LEVELS[level]],source=name,source_setting=None)
                            for key in ("estimates","activity","frames"):
                                data.pop(key)
                            check(meta,data,m,d,tick,level,action)
                            atomic(f,metadata=json.dumps(meta,allow_nan=False,sort_keys=True),**data)
                        assert meta["protocol"]==protocol
                        entry=check(meta,data,m,d,tick,level,action)
                        row["paths"].append(dict(**entry,file=f.name,sha=sha(f)))
                        cpu.log("Complete",n,t,level,action,tick,entry["hit"],entry["retained"])
    assert len(rows)==27
    with (dest/"complete.json").open("x") as f:
        json.dump(dict(rows=rows,protocol=protocol,job=os.environ["SLURM_JOB_ID"]),f,indent=2,allow_nan=False)
    cpu.log("Complete part",part,"paths",sum(len(r["paths"]) for r in rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("part",type=int,choices=(0,1))
    p.add_argument("out")
    run(**vars(p.parse_args()))
