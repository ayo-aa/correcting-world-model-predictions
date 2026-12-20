"""Execute a single disputed decision under a common feedback continuation."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np

from loop_plan import SETTINGS_SHA,sha
from response_design import HORIZON as H,GROUPS

TASKS=GROUPS["bowl"]+GROUPS["stack"]
METHODS=("feedback","wrong")


class Common:
    def __init__(self,policy,step):
        self.policy=policy
        self.step=step

    def select(self,label,memory,goal,request,original,issued,hand,pos,size):
        mode=label if len(issued)<=self.step else "native"
        return self.policy.select(mode,memory,goal,request,original,issued,hand,pos,size)


def source(root,block,index,w):
    task=TASKS[index]
    scene=23000+100*block+index
    folder=root/("placement-grid-v1" if block==0 else "placement-repeat-v1")
    stem=f"{scene}-{task}-w{w}"
    records={}
    for k in METHODS:
        path=folder/(stem+"-"+k+".npz")
        with np.load(path,allow_pickle=False) as z:
            m=json.loads(str(z["metadata"]))
            assert (m["scene"],m["world"],m["task"],m["method"])==(scene,w,task,k)
            d={key:z[key] for key in ("original","issued","physical","qpos","qvel","prefix","latent","trace","images")}
        records[k]=(m,d,sha(path))
    (p,a,_),(q,b,_)=records.values()
    assert p["initial"]==q["initial"] and p["protocol"]==q["protocol"]
    n=min(len(a["issued"]),len(b["issued"]))
    diff=np.flatnonzero(np.any(a["issued"][:n]!=b["issued"][:n],axis=1))
    change=int(diff[0]) if len(diff) else None
    end=min(m["summary"]["success_tick"] if m["summary"]["success"] else m["deadline"] for m in (p,q))
    step=None
    if change is not None and change<end:
        assert change>=21
        step=21+H*((change-21)//H)
        assert all(step in z["trace"][:,0] for z in (a,b))
        for name,k in (("issued",change),("physical",change),("qpos",change+1),("qvel",change+1),
                       ("original",min(n,step+H)),("prefix",2+(step-21)//24)):
            np.testing.assert_array_equal(a[name][:k],b[name][:k])
    else:
        assert p["summary"]["success_tick"]==q["summary"]["success_tick"]
    info=dict(stem=stem,scene=scene,task=task,setting=w,block=block,first=change,step=step,
              parents={k:x[2] for k,x in records.items()})
    return info,records


def prime(a,t):
    """Use only original, complete native chunks through the decision in question."""
    memo={}
    for i,key in enumerate(a["prefix"]):
        start=0 if not i else 21+24*(i-1)
        length=24 if i else 21
        if start>t:
            break
        if start+length<=len(a["original"]):
            memo[str(key)]=(a["latent"][i].copy(),a["original"][start:start+length].copy())
    return memo


def check_path(item,method,record,meta,data):
    parent,z,_=record
    assert parent["initial"]==meta["initial"] and meta["method"]==method
    assert meta["intervention"]==item
    end=min(item["step"]+H,len(z["issued"]))
    n=2+(item["step"]-21)//24
    for key,length in (("issued",end),("original",end),("physical",end),("qpos",end+1),("qvel",end+1),
                       ("prefix",n),("latent",n),("images",n)):
        np.testing.assert_array_equal(data[key][:length],z[key][:length])
    np.testing.assert_array_equal(data["issued"][end:],data["original"][end:])
    assert not data["trace"][data["trace"][:,0]>item["step"],1].any()
    return dict(ticks=meta["summary"]["ticks"],hit=meta["summary"]["success_tick"],retained=meta["retained"])


def run(root,folder,models,blocks):
    import torch
    import praxis_device as device
    import cpu_praxis as cpu
    from praxis_sim import gl
    from closed_loop import atomic
    from placement_loop import identity,environment,episode,wrong
    from placement_control import Predictor,SOURCE,prior_record
    from compare_feedback import Past
    gl.prepare(backend="egl",cache_dir=Path(os.environ["XDG_CACHE_HOME"]))
    torch.set_num_threads(1)
    torch.manual_seed(112)
    device.verify()
    runs=root/"runs"
    bank=runs/"response-support-v1"
    policy=Predictor([runs/name for name in models])
    past=Past(bank,"cpu")
    protocol=identity(policy,bank)
    settings=runs/"option-b-capture-v2/settings.json"
    assert sha(settings)==SETTINGS_SHA
    cfg=json.loads(settings.read_text())["config"]
    assert Path(folder).name==folder and len(set(blocks))==len(blocks)
    dest=runs/folder
    dest.mkdir(exist_ok=True)
    stop=int(os.environ["SLURM_JOB_END_TIME"])-80
    with environment(cfg,"block_in_bowl") as sim:
        obs=sim.reset(23999)
        cpu.log("Renderer",sim.cameras.renderer,obs.exterior.shape)
    rows=[]
    with torch.inference_mode():
        pipe,_=device.load(root)
        for block in blocks:
            for index,task in enumerate(TASKS):
                with environment(cfg,task) as sim:
                    for w in (7,8):
                        item,records=source(runs,block,index,w)
                        assert all(r[0]["protocol"]==protocol for r in records.values())
                        entry=dict(**item,paths={})
                        rows.append(entry)
                        if item["step"] is None:
                            continue
                        selector=Common(policy,item["step"])
                        memo=prime(records["feedback"][1],item["step"])
                        for k in METHODS:
                            file=dest/(item["stem"]+"-"+k+".npz")
                            prior=prior_record(past,SOURCE,wrong(w) if k=="wrong" else w)
                            memory=policy.observe(k,prior)
                            if file.is_file():
                                with np.load(file,allow_pickle=False) as z:
                                    m=json.loads(str(z["metadata"]))
                                    fields={q:z[q] for q in z.files if q!="metadata"}
                            else:
                                if time.time()>stop:
                                    cpu.log("Resume",file.name)
                                    return
                                assert shutil.disk_usage(dest).free>12*1024**3
                                m,fields=episode(sim,item["scene"],k,w,selector,memory,pipe,memo,protocol,False)
                                m["intervention"]=item
                                m["code"]=sha(Path(__file__))
                                m["design"]=sha(Path(__file__).with_name("FIRST_DIFFERENCE.md"))
                                check_path(item,k,records[k],m,fields)
                                atomic(file,metadata=json.dumps(m,allow_nan=False,sort_keys=True),**fields)
                            assert m["code"]==sha(Path(__file__))
                            assert m["design"]==sha(Path(__file__).with_name("FIRST_DIFFERENCE.md"))
                            entry["paths"][k]=dict(**check_path(item,k,records[k],m,fields),sha=sha(file))
                            cpu.log("Complete",file.name,item["step"],m["summary"]["success_tick"],m["retained"])
    assert len(rows)==18*len(blocks)
    with (dest/"complete.json").open("x") as f:
        json.dump(dict(rows=rows,code=sha(Path(__file__)),design=sha(Path(__file__).with_name("FIRST_DIFFERENCE.md"))),f,indent=2)
    cpu.log("Finished",len(rows),sum(len(e["paths"]) for e in rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("folder")
    p.add_argument("--models",nargs="+",required=True)
    p.add_argument("--blocks",nargs="+",type=int,default=[0,1,2])
    run(**vars(p.parse_args()))
