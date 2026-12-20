"""Evaluate how much measured gripper resistance teaches about future contact.

The learner never sees the physical contact bits, success or body identity.
A second audit examines the quality of the training signal on the separate
25-action recordings. One selected interaction teaches each example.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

import gentle_data
import grasp_monitor as m
import measured_feedback as cameras
from motion_evaluation import data,visible
from motion_learner import weights
from partial_execution import CUT,sha
from response_score import grouped
import spectrum_score as archive

PLANS=("native","mix","sense","video")
CLOSE=("native-past","mix-past","sense-past","video-past")
PERTURB=("shuffled-label","shuffled-history")
METHODS=m.MEANS+CLOSE+("mix-command","mix-geometry","mix-video")+PERTURB
TESTS=tuple(("mix-past",z) for z in METHODS if z!="mix-past")
SEEDS=archive.SEEDS
DRAWS=20000
FILES=("grasp_monitor.py","grasp_score.py","motion_learner.py","sensor_geometry.py","gentle_data.py",
       "response_score.py","motion_evaluation.py","spectrum_data.py","continuation_learning.py")


def plan(root):
    out=root/"feedback/grasp"
    out.mkdir(parents=True,exist_ok=True)
    p=out/"design.json"
    spec=dict(parent=archive.plan(root),code={f:sha(Path(__file__).with_name(f)) for f in FILES},
              seeds=SEEDS,threshold=m.TOLERANCE,sensitivity=m.THRESHOLDS,trees=m.TREES,methods=METHODS,
              comparisons=TESTS,draws=DRAWS,
              observation="At the ninth command, use the measured closure, wrist pose, two current cameras "
              "and a proposed 12-command continuation. The history adds actual previous closing commands "
              "and recent measured closure. The video adds the original proposal's future color features.",
              target="Use the gap between requested and reported final closure above 0.10 as a noisy label. "
              "Hold out physical contact throughout learning. For evaluation use simultaneous contact of both "
              "pads at the final control step with the object tracked in the prior benchmark.",
              primary="Small changes, apparent contact learned from mixed practice. Compare use of the past "
              "with the current geometry alone by squared probability error across all 22 changes.",
              choice="For arm or closure pairs estimate the contrast of contact outcomes. Compare the contact "
              "rate of the predicted better of two commands with a uniform choice. Credit ties by half.",
              transfers="First run source and pilot scenes as development, keeping 16 other tasks for transfer. "
              "Assess both scales. Exclude goal and task from model features.",
              controls="Compare ordinary practice with varied movements, a history shuffled within task, "
              "shuffled labels, planned closure alone, an untrained physical rule and the addition of video.",
              inference="Group by paired layout in the source tasks and by task in transfer. Cross group "
              "sampling with resampling of 12 training assignments.")
    text=json.dumps(spec,sort_keys=True,indent=2)+"\n"
    if not p.exists():
        p.write_text(text)
    if p.read_text()!=text:
        raise ValueError("Changed contact comparison")
    return sha(p)


def physical(q):
    bit=q["contact"]&3
    if bit.shape[1:] not in ((25,13),(23,13)):
        raise ValueError("Unexpected physical recording")
    np.testing.assert_array_equal(bit[:,:,0],np.broadcast_to(bit[:,:1,0],bit[:,:,0].shape))
    return bit[:,0,0]==3,bit[:,:,-1]==3


def proposal(q):
    if CUT!=9 or q["hand"].shape[1:]!=(CUT+1,8):
        raise ValueError("Invalid prefix")
    return m.Proposal(visible(q,"spatial"),q["cmd"][:,:CUT,-1].astype(float),
                      q["hand"][:,:,7].astype(float))


def counts(pred,actual):
    if pred.shape!=actual.shape or pred.dtype!=bool or actual.dtype!=bool:
        raise ValueError("Use matched binary values")
    return {k:int(v.sum()) for k,v in {"tp":pred&actual,"tn":~pred&~actual,
                                         "fp":pred&~actual,"fn":~pred&actual}.items()}


def audit(q,features,sensor=None):
    start,end=physical(q)
    cur=m.current(features.prior_control,features.prior_reading)
    output=dict(initial={k:counts(v,start) for k,v in cur.items()})
    if sensor is not None:
        if set(q["split"])!={"train"}:
            raise ValueError("Training instrument check only")
        u=features.paths["finger"][:,:,-1]
        closed=sensor[...,7]
        output["end"]={}
        for t in m.THRESHOLDS:
            check=m.opposed(u,closed,t)
            output["end"][str(t)]={key:counts(check[:,j],end[:,j]) for key,j in
                (("native",0),("other",slice(1,None)),("release",slice(13,19)),("close",slice(19,25)))}
    return output


def shuffle(task,seed):
    ix=np.arange(len(task))
    rng=np.random.default_rng([seed,582])
    for k in sorted(set(task)):
        r=np.flatnonzero(task==k)
        if len(r)<2:
            raise ValueError("No within-task donor")
        perm=rng.permutation(r)
        ix[perm]=np.roll(perm,1)
    return ix


def predictions(b,z,plans,tests,seeds=SEEDS,trees=m.TREES):
    """Test against one measured end label per assigned practice state."""
    if (set(b["split"])!={"train"} or any(set(q["scene"])&set(b["scene"]) for q in tests.values())):
        raise ValueError("Training and test states overlap")
    past=proposal(b)
    train=m.encode(past)
    query={k:proposal(q) for k,q in tests.items()}
    baseline={k:m.comparator(q) for k,q in query.items()}
    test={k:m.encode(q) for k,q in query.items()}
    for key in m.MEANS:
        yield key,-1,{k:x[key] for k,x in baseline.items()}
    r=np.arange(len(b["scene"]))
    w=weights(b["task"],b["scene"],r)
    for i,seed in enumerate(seeds):
        for policy in PLANS:
            chosen=plans[policy][i]
            indicator=m.selected(past.paths,z["sensor"],chosen)
            for v in (m.VIEWS if policy=="mix" else ("past",)):
                queries={k:x[v] for k,x in test.items()}
                x=train[v][r,chosen]
                yield policy+"-"+v,seed,m.estimate(x,indicator,w,seed,queries,trees)
                if policy=="mix" and v=="past":
                    ids=shuffle(b["task"],seed)
                    yield PERTURB[0],seed,m.estimate(x,indicator[ids],w,seed,queries,trees)
                    # Move only the observed history among rows. The current reading,
                    # command and all object features of the original example remain.
                    altered=x.copy()
                    before=train["geometry"].shape[-1]-3
                    length=m.history(past.prior_control,past.prior_reading).shape[1]
                    altered[:,before:before+length]=x[ids,before:before+length]
                    yield PERTURB[1],seed,m.estimate(altered,indicator,w,seed,queries,trees)


def aggregate(q,scores,n,comparisons=TESTS):
    """Resample assignments and evaluation groups. Preserve each matched pair."""
    metrics=None
    base={}
    units=None
    for k,rows in scores.items():
        if len(rows) not in (1,n):
            raise ValueError("Incomplete training assignment")
        fields=tuple(rows[0])
        if metrics is None:
            metrics=fields
        if metrics!=fields:
            raise ValueError("Different metric sets")
        g=[]
        for s in rows:
            labels,values=grouped(q,np.column_stack([s[v] for v in metrics]))
            if units is None:
                units=labels
            np.testing.assert_array_equal(units,labels)
            g.append(values)
        base[k]=np.broadcast_to(np.stack(g),(n,len(units),len(metrics)))
    for left,right in comparisons:
        base[left+"__minus__"+right]=base[left]-base[right]
    rng=np.random.default_rng(2743)
    a=rng.multinomial(n,np.ones(n)/n,size=DRAWS)/n
    g=len(units)
    b=rng.multinomial(g,np.ones(g)/g,size=DRAWS)/g
    result={}
    for k,v in base.items():
        mean=v.mean((0,1))
        sample=np.einsum("si,ijk,sj->sk",a,v,b,optimize="greedy")
        bounds=np.percentile(sample,[2.5,97.5],axis=0).T
        result[k]={m:dict(mean=float(x),interval=band.tolist(),units=group.tolist())
                   for m,x,band,group in zip(metrics,mean,bounds,v.mean(0).T,strict=True)}
    return result,units


def run(root,phase):
    spec=plan(root)
    print("Grip study",spec,flush=True)
    if phase=="plan":
        return
    _,ref,q=data(root,phase)
    b,z=archive.training(root,64)
    for k in ("scene","call","task","hand"):
        np.testing.assert_array_equal(ref[k],b[k])
    plans,digest=archive.archive(root,64,b,z,archive.plan(root))
    folder=root/"feedback/grasp"/phase
    folder.mkdir(parents=True,exist_ok=True)
    tests={"large":q,"small":gentle_data.dataset(root,phase,q)}
    y={}
    for name,x in tests.items():
        if phase=="held" and (len(set(x["task"]))!=16 or len(x["scene"])!=384):
            raise ValueError("Require the complete transfer evaluation")
        y[name]=physical(x)[1]
    checked={"train":audit(ref,proposal(ref),cameras.read(root,ref)["sensor"]),
             "test":audit(q,proposal(q))}
    print("Current test indications",checked["test"]["initial"],flush=True)
    (folder/"indicators.json").write_text(json.dumps(checked,indent=2)+"\n")
    pred={k:{} for k in tests}
    for method,seed,values in predictions(b,z,plans,tests):
        for k,x in values.items():
            pred[k].setdefault(method,[]).append(x)
        if method=="video-past":
            print("Assignment",seed,flush=True)
    for name,x in tests.items():
        a=pred[name]
        if set(a)!=set(METHODS):
            raise ValueError("Missing conditional forecast")
        rows={key:[m.metrics(value,y[name]) for value in samples] for key,samples in a.items()}
        scores,units=aggregate(x,rows,len(SEEDS))
        record=dict(plan=spec,assignments=digest,units=units.tolist(),stats=scores)
        (folder/(name+".json")).write_text(json.dumps(record,allow_nan=False,indent=1)+"\n")
        np.savez_compressed(folder/(name+".npz"),plan=spec,seeds=SEEDS,assignments=digest,
            **{k:np.stack(v) for k,v in a.items()},**{k:x[k] for k in ("task","scene","call","cell")})
        print(name,{k:round(scores[k]["brier"]["mean"],4) for k in METHODS},flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("phase",choices=("plan","pilot","source","held"))
    args=ap.parse_args()
    run(args.root,args.phase)
