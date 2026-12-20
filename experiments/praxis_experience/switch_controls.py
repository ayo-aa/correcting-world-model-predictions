"""Cross the original, uncorrected and feedback arm paths with each grip.

Switch the commanded closure while keeping all 12 pose entries identical.
Split a total difference using both possible orders of substitution. The
components describe these counterfactual paths in the simulator.
"""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
import json
import numpy as np

import retarget_sim as sim
import retarget_trial as trial
import reuse_trial as base
from image_tracks import project
from reliability_contrast import bodies
from reliability_ranking import group_matrix, summarize
from loop_plan import sha

KEYS = ("repeat","prior","learned")
MATRIX = tuple(product(KEYS,repeat=2))
LABELS = tuple(a if a==b else a+"+"+b for a,b in MATRIX)
PAIRS = (("learned","prior"),("learned","repeat"),("prior","repeat"))


def plan(root):
    parent,_ = base.plan(root)
    directory = root/"switch"
    directory.mkdir(exist_ok=True)
    p = directory/"protocol.json"
    record = dict(parent=parent, code={k:sha(Path(__file__).with_name(k))
                         for k in ("retarget_sim.py","switch_controls.py")},
        arms=KEYS, grips=KEYS, labels=LABELS, comparisons=PAIRS,
        question="How much of the physical difference between feedback and no feedback can we "
                 "attribute to changing closure while the arm trajectory stays exactly fixed?",
        paths="Run all nine combinations on each of four goals per decision, with the recorded "
              "original starting state. Check all diagonal combinations against the prior experiments.",
        estimand="Score each color in a goal, then average over colors. Estimate a grip component "
                 "by averaging the change in distance under each of the two arm paths. Use the "
                 "same rule for the arm component. Also report the interaction between the changes.",
        generalization="The two development tasks motivated this comparison. Group the remaining 16 "
                       "tasks separately, keeping the same-video and different-video goals distinct.")
    msg=json.dumps(record,indent=2,sort_keys=True)+"\n"
    if not p.exists():
        p.write_text(msg)
    if p.read_text()!=msg:
        raise ValueError("Different swap design")
    return sha(p),parent


def swap(paths,methods):
    if paths.ndim!=4 or paths.shape[1]!=len(methods) or paths.shape[2:]!=(15,13):
        raise ValueError("Unexpected command dimensions")
    old={k:paths[:,list(methods).index(k)] for k in KEYS}
    out=np.stack([np.concatenate((old[a][...,:12],old[b][...,12:]),axis=-1) for a,b in MATRIX],axis=1)
    for k,(a,b) in enumerate(MATRIX):
        np.testing.assert_array_equal(out[:,k,:,:12],old[a][:,:,:12])
        np.testing.assert_array_equal(out[:,k,:,12],old[b][:,:,12])
    return out


def prepare(root,phase,paths,spec,parent):
    out=root/"switch"/phase
    out.mkdir(exist_ok=True)
    for path in paths:
        with np.load(path,allow_pickle=False) as f:
            if str(f["spec"])!=parent or sha(root/"cross"/path.name)!=str(f["source"]):
                raise ValueError("Missing prior plans")
            np.testing.assert_array_equal(f["pair"],trial.PAIRED)
            np.testing.assert_array_equal(f["methods"],base.METHODS)
            commands=swap(f["paths"],f["methods"])
            dest=out/path.name
            if dest.exists():
                with np.load(dest,allow_pickle=False) as g:
                    if str(g["spec"])!=spec or str(g["parent"])!=sha(path):
                        raise ValueError("Old paths have changed")
                    np.testing.assert_array_equal(commands,g["paths"])
            else:
                with dest.open("xb") as s:
                    np.savez_compressed(s,source=f["source"],parent=sha(path),spec=spec,paths=commands,
                                        methods=LABELS,pair=f["pair"])


def components(out,a,b):
    aa,bb,ab,ba=(out[...,MATRIX.index(x)] for x in ((a,a),(b,b),(a,b),(b,a)))
    grip_a=aa-ab
    grip_b=ba-bb
    arm_a=aa-ba
    arm_b=ab-bb
    grip=(grip_a+grip_b)/2.
    arm=(arm_a+arm_b)/2.
    np.testing.assert_allclose(aa-bb,grip+arm,rtol=1.e-11,atol=1.e-11)
    return dict(total=aa-bb,grip=grip,arm=arm,interaction=grip_a-grip_b,
                grip_first=grip_b,grip_last=grip_a,arm_first=arm_b,arm_last=arm_a)


def evaluate(root,phase,paths,spec,parent):
    rows=[]
    ids=[]
    for path in paths:
        orig=root/"cross"/path.name
        plan_file=root/"switch"/phase/path.name
        with np.load(orig,allow_pickle=False) as f, np.load(plan_file,allow_pickle=False) as request:
            if str(request["source"])!=sha(orig) or str(request["parent"])!=sha(path):
                raise ValueError("Stale plans")
            target=f["positions"][trial.TARGET,15]
            keys=bodies(f["objects"])
            keys=keys[keys>=0]
            meta=json.loads(str(f["metadata"]))
        with np.load(root/("swapped-"+phase)/path.name,allow_pickle=False) as r, np.load(
                root/("tested-"+phase)/path.name,allow_pickle=False) as b:
            for record,source,study,methods in [(r,plan_file,spec,LABELS),(b,path,parent,base.METHODS)]:
                if (not record["verified"] or str(record["script"])!=sha(sim.__file__) or
                        str(record["source"])!=sha(orig) or str(record["requested"])!=sha(source)
                        or str(record["spec"])!=study):
                    raise ValueError("Changed measurement")
                np.testing.assert_array_equal(record["methods"],methods)
                np.testing.assert_array_equal(record["pair"],trial.PAIRED)
                for k in ("task","scene","call"):
                    if meta[k]!=record[k].item():
                        raise ValueError("Wrong trial")
            for k in KEYS:
                for f in sim.READ:
                    np.testing.assert_array_equal(r[f][:,LABELS.index(k)],b[f][:,base.METHODS.index(k)])
            actual=r["positions"][:,:,-1]
            def errors(x,y):
                return np.linalg.norm(x-y[:,None],axis=-1)
            body=errors(actual,target)*1000.
            screen=errors(project(actual),project(target))
            rows.append(np.stack([z[:,:,keys].mean(-1) for z in (body,screen)],axis=2))
            ids.append((meta["task"],meta["scene"],meta["call"],str(r["job"])))
    t,s,c,j=map(np.array,zip(*ids,strict=True))
    if phase=="held" and set(zip(t,s,c,strict=True))!={(a,b,k) for a in trial.NEW_TASKS
                 for b in sim.native.SEEDS for k in sim.native.CALLS}:
        raise ValueError("Incomplete transfer set")
    units,w=group_matrix(t,s,t)
    data=np.stack(rows)
    metrics={}
    for m,domain in enumerate(("mm","pixels")):
        for i,key in enumerate(("action","video")):
            v=data[:,i*2:i*2+2,:,m].mean(1)
            z={a+"__minus__"+b:components(v,a,b) for a,b in PAIRS}
            z["matrix"]={k:v[:,n] for n,k in enumerate(LABELS)}
            result=summarize(z,w,phase=="held")
            metrics[domain+"-"+key]=result
            print(domain,key,{k:round(x[0],4) for k,x in result["learned__minus__prior"].items()})
    path=root/"switch"/(phase+"-"+str(len(t)))
    meta=dict(protocol=spec, units=units.tolist(), jobs=np.unique(j).tolist(), results=metrics)
    path.with_suffix(".json").write_text(json.dumps(meta,indent=1,allow_nan=False)+"\n")
    np.savez_compressed(path.with_suffix(".npz"),spec=spec,task=t,scene=s,call=c,labels=LABELS,error=data)


def run(root,phase,score):
    spec,parent=plan(root)
    if phase=="plan":
        return
    paths=sorted((root/"reuse"/phase).glob("*.npz"))
    if not paths or (phase=="held" and len(paths)!=96):
        raise ValueError("Missing commands")
    (evaluate if score else prepare)(root,phase,paths,spec,parent)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("phase",choices=("plan","source","held"))
    p.add_argument("--evaluate",action="store_true")
    a=p.parse_args()
    run(a.root,a.phase,a.evaluate)
