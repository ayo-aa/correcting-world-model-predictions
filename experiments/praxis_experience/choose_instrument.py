"""Replace camera outcomes with exact displacements for the same chosen actions.

An evaluator-only comparison holds the acquisition history and rejected
observations fixed. It tests whether noisy camera labels during fitting
account for the difference between the two acquired training sets.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

import choose_study as experiment
from continuation_learning import forest
import grip_pairs as g
from partial_execution import sha

base=experiment.base
MODES=experiment.policy.MODES
SETUP=("camera","exact")
CONTRASTS=tuple((v+"-"+k,"random-"+k) for k in SETUP for v in MODES if v!="random")
CONTRASTS+=tuple((v+"-camera",v+"-exact") for v in MODES)


def plan(root):
    path=root/"feedback/choose/instrument.json"
    record=dict(base=experiment.plan(root),code=sha(__file__),tests=CONTRASTS,limit=g.LIMIT,
        design="Preserve the selected starts and every missing track. Replace the two measured camera "
               "positions in the training labels with exact positions from the corresponding simulator "
               "branches. Reproduce original predictions exactly before scoring the change.",
        caution="Camera feedback still influenced adaptive choices. The random and fixed selectors "
                "make their decisions independently of measured outcomes. The exact labels serve "
                "only to diagnose sensor noise.")
    text=json.dumps(record,sort_keys=True,indent=2)+"\n"
    if not path.exists():
        path.write_text(text)
    if path.read_text()!=text:
        raise ValueError("Changed measurement comparison")
    return sha(path)


def run(root,phase):
    spec=plan(root)
    print("Camera control",spec,flush=True)
    if phase=="plan":
        return
    b,z=base.f.design.training(root,64)
    t=g.inputs(base.f.audit.proposal(b))
    _,_,large=base.f.data(root,phase)
    if phase=="held" and (len(large["task"])!=384 or len(set(large["task"]))!=16):
        raise ValueError("Incomplete transfer evaluation")
    for level,kind in experiment.LEVELS.items():
        folder=root/"feedback/choose"/level
        choices,_,identity=experiment.acquire(root,level,b,z,t,experiment.plan(root))
        q=base.f.gentle_data.dataset(root,phase,large) if level=="low" else large
        query=g.inputs(base.f.audit.proposal(q))
        event=base.mm(base.vector(q["displacement"]))>g.LIMIT
        with np.load(folder/(phase+".npz"),allow_pickle=False) as f:
            if str(f["exposure"])!=identity or str(f["protocol"])!=experiment.plan(root):
                raise ValueError("Different choices")
            np.testing.assert_array_equal(f["seeds"],experiment.SEEDS)
            for k in ("task","scene","cell","call"):
                np.testing.assert_array_equal(f[k],q[k])
            old={n:f[n] for n in MODES}
        sizes={}
        labels={}
        raw={}
        for name in MODES:
            sizes[name]=[]
            for i,(seed,a) in enumerate(zip(experiment.SEEDS,choices[name],strict=True)):
                ids,j,y=g.read(z,a[:,0],np.full(len(a),kind))
                np.testing.assert_array_equal(a[:,1],np.isin(a[:,0],ids))
                true=b["displacement"][ids[:,None],g.ACTIONS[j]]
                w=base.f.weights(b["task"],b["scene"],ids)
                sensor=base.mm(y[:,1]-y[:,0])>g.LIMIT
                exact=base.mm(true[:,1]-true[:,0])>g.LIMIT
                later=~np.isin(ids,a[:experiment.policy.INITIAL,0])
                sizes[name].append([int(later.sum()),int(sensor[later].sum()),int(exact[later].sum()),
                    int((~sensor&exact&later).sum()),int((sensor&~exact&later).sum())])
                for k,h in (("camera",sensor),("exact",exact)):
                    net=forest(seed,g.TREES).fit(t.core[ids,j],h.astype(float),sample_weight=w)
                    p=np.where(query.orientation==0.,0.,g.predict(net,query.core)).clip(0.,1.)
                    if k=="camera":
                        np.testing.assert_array_equal(p,old[name][i])
                    else:
                        raw.setdefault(name,[]).append(p)
                    labels.setdefault(name+"-"+k,[]).append(base.event_score(event,p))
        scores,groups=base.f.audit.aggregate(q,labels,len(experiment.SEEDS),CONTRASTS)
        result=dict(spec=spec,exposure=identity,columns=["usable","camera","exact","miss","false"],
                    practice=sizes,groups=groups.tolist(),scores=scores)
        (folder/(phase+"-control.json")).write_text(json.dumps(result,indent=1,allow_nan=False)+"\n")
        np.savez_compressed(folder/(phase+"-control.npz"),spec=spec,exposure=identity,
                             **{k:np.stack(v) for k,v in raw.items()})
        print(phase,level,{k:round(scores[k+"-exact"]["brier"]["mean"],4) for k in MODES},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("phase",choices=("plan","pilot","source","held"))
    a=parser.parse_args()
    run(a.root,a.phase)
