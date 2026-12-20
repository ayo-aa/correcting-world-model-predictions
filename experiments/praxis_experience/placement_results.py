"""Aggregate matched controllers after the independent physical replay."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
import csv
import json
import numpy as np

from audit_placement import check_commands
from loop_plan import sha, SETTINGS_SHA
from placement_goal import Goal
from response_design import GROUPS, WORLDS

METHODS=("native","advance","both","sync","feedback","wrong","off","empty","timing")
TASKS=GROUPS["bowl"]+GROUPS["stack"]
PANELS={"novel":(7,8),"ordinary":(0,),"fitted_changes":(1,2,3,4,5,6),
        "joint_grid":tuple(range(9)), "delay":(1,2), "friction":(3,4),
        "all_changes":tuple(range(1,9))}


def changes(a,b):
    """Return the first differing row in the shared part of two paths."""
    n=min(len(a),len(b))
    if not n:
        return None
    assert a.shape[1:]==b.shape[1:]
    t=np.flatnonzero(np.any((a[:n]!=b[:n]).reshape(n,-1),axis=1))
    return int(t[0]) if len(t) else None


def check_source(info,root):
    assert info["settings"]==SETTINGS_SHA
    assert sha(root/"response-support-v1"/"support.npz")==info["source"]
    for name,value in info["weights"].items():
        assert sha(root/name/"best.pt")==value
    for name,value in info["code"].items():
        assert sha(Path(__file__).with_name(name))==value, name


def records(audits):
    indexed={}
    for file in audits:
        data=json.loads((file/"complete.json").read_text())
        assert data["source"]==sha(Path(__file__).with_name("audit_placement.py"))
        assert data["settings"]==SETTINGS_SHA and data["count"]==len(data["rows"])
        assert data["ticks"]==sum(row["ticks"] for row in data["rows"])
        assert data["checks"]==sum(row["checked"] for row in data["rows"])
        for row in data["rows"]:
            assert row["file"] not in indexed
            indexed[row["file"]]=row
    return indexed


def load_one(path,audited,task,scene,w,method):
    assert audited["sha"]==sha(path)
    with np.load(path,allow_pickle=False) as f:
        m=json.loads(str(f["metadata"]))
        assert (task,scene,w,method)==tuple(m[n] for n in ("task","scene","world","method"))
        assert m["seed"]==scene*1000
        assert audited["ticks"]==check_commands(f,m)
        assert audited["checked"]==m["contact_checks"]
        num=len(f["prefix"])
        assert len(f["images"])==len(f["latent"])==len(f["timing"])==num
        if method in METHODS[4:]:
            goal=Goal(**m["goal"])
            scores=f["activity"]
            xyz=f["estimates"]
            assert len(xyz)==len(scores)
            np.testing.assert_array_equal(scores,goal.evaluate(xyz[...,:3],xyz[...,3]))
        data={k:f[k] for k in ("original","qpos","qvel","issued","physical","trace","prefix",
                               "activity","images","latent","conditions","changes","timing")}
    np.testing.assert_array_equal(data["changes"],np.any(data["original"]!=data["issued"],axis=1))
    return m,data


def paired(u,v):
    """Compare external commands, applied motion, state and policy history."""
    x,y=u[1],v[1]
    out={k:changes(x[k],y[k]) for k in ("original","issued","physical","qpos","activity","trace","prefix")}
    r=out["trace"]
    if r is not None:
        assert x["trace"][r,0]==y["trace"][r,0]
        out["trace"]=int(x["trace"][r,0])
    if out["activity"] is not None:
        out["activity"]=int(x["trace"][out["activity"],0])
    n=min(len(x["physical"]),len(y["physical"]))
    t=out["physical"]
    np.testing.assert_array_equal(x["qpos"][:(n if t is None else t)+1],y["qpos"][:(n if t is None else t)+1])
    if t is None:
        assert len(x["physical"])==len(y["physical"])
        assert u[0]["summary"]==v[0]["summary"]
    k=out["prefix"]
    common=min(len(x["prefix"]),len(y["prefix"])) if k is None else k
    assert common>=2
    for name in ("latent","images"):
        np.testing.assert_array_equal(x[name][:common],y[name][:common])
    steps=min(n,21+(common-1)*24)
    np.testing.assert_array_equal(x["original"][:steps],y["original"][:steps])
    if k is not None:
        out["prefix"]=21+(k-1)*24
        assert t is not None and t<out["prefix"]
    out["pre_hit"]=bool(t is not None and all(m["summary"]["success_tick"] is None or
                       t<m["summary"]["success_tick"] for m,d in (u,v)))
    return out


def summarize(trial):
    m,d=trial
    s=m["summary"]
    hit=s["success_tick"]
    condition=d["conditions"]
    known=m["retained"] is not None
    steps=len(d["issued"])
    end=steps if hit is None else hit
    ac=d["trace"]
    shift=np.flatnonzero(d["changes"])
    return dict(success=int(s["success"]),hit=hit,retained=int(m["retained"] is True),
                late=int(hit is not None and not known),
                dropped=int(m["retained"] is False),continuous=int(known and np.all(condition[hit:])),
                changed=int(len(shift)>0),before=int(any(shift<end)),
                post_decisions=int(sum((ac[:,0]>=end)&(ac[:,1]>0))),
                post=int(hit is not None and bool(d["changes"][hit:].any())),
                changed_rows=len(shift),first_change=m["first_change"],ticks=steps,
                contacts=m["contact_checks"],job=m["job"],calls=len(d["prefix"]),
                cached=int(d["timing"][:,2].sum()),windows=len(ac),
                choices=dict(Counter(int(i) for i in ac[:,1])),
                off_table=int(s["object_off_table"]),grasp=s["grasp_ticks"])


def panel(rows,methods):
    tallies={}
    for name in methods:
        q=[row["methods"][name] for row in rows]
        total={k:sum(d[k] for d in q) for k in
               ("success","retained","late","dropped","continuous","changed","before","post_decisions",
                "post","changed_rows","ticks","contacts","calls","cached","windows","off_table")}
        assert total["success"]==total["retained"]+total["late"]+total["dropped"]
        total["choices"]={str(k):sum(d["choices"].get(k,0) for d in q) for k in range(-1,4)}
        tallies[name]=total
    report={}
    for name in methods:
        values={}
        for metric in ("success","retained","continuous"):
            diffs=defaultdict(list)
            for r in rows:
                methods_r=r["methods"]
                d=methods_r["feedback"][metric]-methods_r[name][metric]
                diffs[r["task"]].append(d)
            all_values=np.asarray(list(diffs.values()),float)
            scores=all_values.mean(1)
            rng=np.random.default_rng(9147)
            samples=rng.choice(scores,size=(100000,len(scores)),replace=True).mean(1)
            values[metric]=dict(gained=int((all_values==1).sum()),lost=int((all_values==-1).sum()),
                                task_diff=float(scores.mean()),task_interval=np.quantile(samples,[.025,.975]).tolist(),
                                by_task=dict(zip(diffs,map(float,scores))))
        pairs=[r["pairs"][name] for r in rows]
        values["different"]={k:sum(int(d[k] is not None) for d in pairs) for k in pairs[0] if k!="pre_hit"}
        values["before_success"]=sum(int(d["pre_hit"]) for d in pairs)
        report[name]=values
    return dict(starts=len(rows),counts=tallies,feedback_comparison=report)


def compute(folder,audits,blocks,worlds,methods=METHODS,ids=range(9)):
    archive=records(audits)
    assert len(archive)==len(blocks)*len(worlds)*len(methods)*len(ids)
    protocol=None
    starts={}
    table=[]
    for block,i,w in product(blocks,ids,worlds):
        scene=23000+100*block+i
        task=TASKS[i]
        trials={}
        for k in methods:
            fn=f"{scene}-{task}-w{w}-{k}.npz"
            trials[k]=load_one(folder/fn,archive.pop(fn),task,scene,w,k)
            m,d=trials[k]
            if protocol is None:
                protocol=m["protocol"]
                check_source(json.loads(protocol),folder.parent)
            assert m["protocol"]==protocol
            signature=(m["initial"],m["prompt"],m["deadline"],m["goal"],tuple(d["prefix"][:2]))
            assert starts.setdefault(scene,signature)==signature
        first=trials["native"][1]
        for meta,item in trials.values():
            for key,n in (("original",45),("physical",21),("qpos",22),("qvel",22),("images",2)):
                np.testing.assert_array_equal(first[key][:n],item[key][:n])
        table.append(dict(scene=scene,task=task,world=w,block=block,settings=WORLDS[w],
                          methods={k:summarize(x) for k,x in trials.items()},
                          pairs={k:paired(trials["feedback"],x) for k,x in trials.items()}))
    assert not archive
    sets={**PANELS,**{f"w{i}":(i,) for i in worlds}}
    panels={key:panel([r for r in table if r["world"] in which],methods)
            for key,which in sets.items() if set(which).issubset(worlds)}
    return dict(protocol=json.loads(protocol),data=table,panels=panels,episodes=len(table)*len(methods))


def write(result,dest):
    dest.mkdir(exist_ok=False)
    (dest/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    with (dest/"episodes.csv").open("x",newline="") as file:
        writer=None
        for r in result["data"]:
            for name,entry in r["methods"].items():
                row=dict(task=r["task"],scene=r["scene"],world=r["world"],delay=r["settings"][0],
                         friction=r["settings"][1],method=name,**entry)
                row.pop("choices")
                row.update({"feedback_"+k:v for k,v in r["pairs"][name].items()})
                if writer is None:
                    writer=csv.DictWriter(file,fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
    print("Verified",result["episodes"],"episodes")
    for key,info in result["panels"].items():
        print(key,info["starts"],"starts",
              " ".join(f"{k} {v['success']}/{v['retained']}/{v['late']}" for k,v in info["counts"].items()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("audits",type=Path,nargs="+")
    p.add_argument("--blocks",nargs="+",type=int,default=[0])
    p.add_argument("--worlds",nargs="+",type=int,default=list(range(9)))
    a=p.parse_args()
    write(compute(a.folder,a.audits,a.blocks,a.worlds),a.dest)
