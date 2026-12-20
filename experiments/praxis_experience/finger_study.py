"""Test transfer of finger-response predictions to contact and object movement.

The decision experiment uses the same two menus of altered actions as the
camera experiments. The contact estimator sees a single demonstration per
practice state. Compare different ways to interpret that same demonstration.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

import finger_response as model
import gentle_data
import gentle_score
import grasp_records as records
import grasp_score as audit
import grasp_trace
from hypothesis_score import targets,preparation,assess
from motion_baseline import rule
from motion_evaluation import data,LABELS
from motion_learner import weights
from motion_sensitivity import detection,vector
from partial_execution import sha
import spectrum_score as design

SEEDS=design.SEEDS
CODE=("finger_response.py","finger_study.py","grasp_records.py","motion_baseline.py",
      "hypothesis_score.py","motion_sensitivity.py","gentle_score.py","motion_evaluation.py")
OBS=("mix-model","mix-gap","native-model","control","request","repeat","shuffle","oracle")
MOVES=OBS+("gate","fall","ignore")
OTHER=tuple(("mix-model",v) for v in OBS if v!="mix-model")
PAIRS=tuple(("mix-model",v) for v in MOVES if v!="mix-model")
KEYS=("arm","grip","effect","position","decision","original")


def plan(root):
    folder=root/"feedback/timing"
    folder.mkdir(exist_ok=True,parents=True)
    path=folder/"design.json"
    cfg=dict(base=audit.plan(root),capture=grasp_trace.freeze(root/"grip-design")[0],
        code={f:sha(Path(__file__).with_name(f)) for f in CODE},trees=model.TREES,
        seeds=SEEDS,draws=audit.DRAWS,thresholds=[model.MIN_REQUEST,model.RATE,model.TOL,model.FLOOR],
        evidence="Observe the previous nine commands and the current camera and wrist measurements. "
                 "For each practice situation collect one trajectory of 12 gripper readings.",
        target="Compare gap labels to residuals from free closing dynamics learned on selected practice. "
               "Evaluate joint contact with the tracked object at each of the 12 control steps.",
        practice="Use the frozen mixed and ordinary acquisition plans, 64 training scenes. "
                 "Fit the dynamics from observed changes exceeding 20% of a closing request over .05.",
        primary="At small changes compare mixed practice with estimated dynamics against raw gaps. "
                "Score squared contact probability error per step and grip effect in millimeters.",
        controls="Check ordinary exposures, within-task label permutation, closure alone, mean closure "
                 "and extending the forecast of final contact over the entire movement.",
        displacement="Weight commanded movement by contact probability averaged across each step. "
                     "Use identical integration when giving the rule true contact as a separate diagnostic.",
        other="Score all commands, the larger interventions and local selection after goals arrive. "
              "Evaluate grip pairs over 5 mm separately as a diagnostic dependent on realized outcomes.",
        eligibility="Source tasks are development. Restrict held evaluation to the 16 separate tasks. "
                    "Exclude simulator contact from estimation. Resample paired layouts or held tasks "
                    "and practice assignments independently.",comparisons=PAIRS)
    body=json.dumps(cfg,sort_keys=True,indent=2)+"\n"
    if not path.exists():
        path.write_text(body)
    if path.read_text()!=body:
        raise ValueError("Changed timing analysis")
    return sha(path)


def summarize(s,y):
    if y.dtype!=bool or s.shape!=y.shape or y.shape[2]!=12:
        raise ValueError("Expected one binary contact label per time step")
    v=s[:,1:]-y[:,1:].astype(float)
    e=v*v
    delta=(s-y.astype(float))
    a,b=((13,19) if s.shape[1]==25 else (7,13))
    d=delta[:,b:b+6]-delta[:,a:a+6]
    return dict(all=e.mean((1,2)),first=e[:,:,:3].mean((1,2)),end=e[:,:,-1].mean(1),
                duration=np.abs(v.sum(2)).mean(1),contrast=(d*d).mean((1,2)),
                accurate=((s[:,1:]>=.5)==y[:,1:]).mean((1,2)))


def train(train_p,task,weight,trace,plans,test_p,seeds=SEEDS,trees=model.TREES):
    """Learn from the selected sensor values. The evaluator owns all true contacts."""
    x=model.encode(train_p)
    tests={k:model.encode(p) for k,p in test_p.items()}
    r=np.arange(len(task))
    for i,seed in enumerate(seeds):
        for strategy in ("native","mix"):
            picked=plans[strategy][i]
            servo,labels=model.reveal(train_p,trace,picked)
            if strategy=="mix":
                labels["shuffle"]=labels["model"][audit.shuffle(task,seed)]
            for mode,y in labels.items():
                if strategy=="native" and mode!="model":
                    continue
                method=strategy+"-"+mode if mode!="shuffle" else mode
                forest=model.learn(x[r,picked],y,weight,seed,trees)
                estimates={k:model.predict(forest,v) for k,v in tests.items()}
                yield method,seed,vars(servo),estimates


def forecast(q,p,y,pred):
    u=p.paths["finger"].clip(0.,1.)
    truth=y[:,:,1:]
    prob=dict(pred)
    prob["repeat"]=[np.broadcast_to(s[:,:,-1:],s.shape) for s in pred["mix-model"]]
    prob["control"]=[(u>=.5).astype(float)]
    prob["request"]=[u]
    prob["oracle"]=[truth.astype(float)]
    if set(prob)!=set(OBS):
        raise ValueError("Incomplete contact control")
    scores={name:[summarize(s,truth) for s in rows] for name,rows in prob.items()}
    move={name:[model.integrate(p,s,y[:,:,:1] if name=="oracle" else None)
                for s in cases] for name,cases in prob.items()}
    priors=rule(p.paths)
    for v in ("gate","fall"):
        move[v]=[priors[v]]
    ix=([0]+list(range(1,7))*4 if u.shape[1]==25 else [0]+list(range(1,7))*3+[0]*4)
    move["ignore"]=[priors["gate"][:,ix]]
    np.testing.assert_array_equal(vector(move["ignore"][0]),0.)
    goals=targets(preparation(q))
    labels=LABELS if u.shape[1]==25 else gentle_score.NAMES
    outcomes={}
    detect={}
    for name,cases in move.items():
        outcomes[name]=[]
        detect[name]=[]
        for arr in cases:
            values=assess(q,arr,goals)
            row={k:values[:,labels.index(k)] for k in KEYS}
            if u.shape[1]==25:
                row.update(gain=values[:,labels.index("improvement")],full=values[:,labels.index("selected")])
            else:
                row.update(gain=values[:,labels.index("gain")],full=row["decision"])
            outcomes[name].append(row)
            detect[name].append(detection(vector(q["displacement"]),vector(arr),threshold=5.))
    return scores,outcomes,detect


def verify(q,trace,p):
    """Audit the historical detector as an instrument, outside of training."""
    y=(trace.pads[:,:,1:]&3)==3
    u=p.paths["finger"]
    n,m,h=u.shape
    if u.shape!=trace.closure.shape:
        raise ValueError("Invalid closure shape")
    prior=np.repeat(p.prior_reading,m,axis=0)
    request=u.reshape(-1,h)
    measured=trace.closure.reshape(-1,h)
    def info(label):
        errors=label[:,1:]!=y[:,1:]
        return dict(total=int(errors.size),per_step=errors.mean((0,1)).tolist(),
                    error=float(errors.mean()),counts=audit.counts(label[:,1:],y[:,1:]))
    def check(servo):
        return info(model.detect(prior,request,measured,servo).reshape(u.shape))
    return info(model.opposed(u,trace.closure)),check


def run(root,phase):
    spec=plan(root)
    print("Timing study",spec,flush=True)
    if phase=="plan":
        return
    out=root/"feedback/timing"/phase
    out.mkdir(parents=True,exist_ok=True)
    _,reference,large=data(root,phase)
    small=gentle_data.dataset(root,phase,large)
    tests=dict(large=large,small=small)
    b,z=design.training(root,64)
    for k in ("task","scene","call","hand"):
        np.testing.assert_array_equal(reference[k],b[k])
    picked,source=design.archive(root,64,b,z,design.plan(root))
    if (set(b["split"])!={"train"} or set(b["scene"])&set(large["scene"])
        or (phase=="held" and (len(large["scene"])!=384 or len(set(large["task"]))!=16))):
        raise ValueError("Check the training and evaluation split")
    w=weights(b["task"],b["scene"],np.arange(len(b["scene"])))
    train_trace=records.load(root,b,"ten")
    np.testing.assert_array_equal(train_trace.closure[:,:,-1],z["sensor"][:,:,7])
    test_p={k:audit.proposal(q) for k,q in tests.items()}
    saved={k:{} for k in tests}
    coef=[]
    for name,seed,servo,pred in train(audit.proposal(b),b["task"],w,train_trace,picked,test_p):
        if name=="mix-model":
            coef.append(servo)
            print("Practice",seed,servo,flush=True)
        for k,v in pred.items():
            saved[k].setdefault(name,[]).append(v)
    for k,q in tests.items():
        trace=records.load(root,q,k)
        y=(trace.pads&3)==3
        scores,effects,hits=forecast(q,test_p[k],y,saved[k])
        gap,check=verify(q,trace,test_p[k])
        readings=[check(model.Servo(**v)) for v in coef]
        a,g=audit.aggregate(q,scores,len(SEEDS),OTHER)
        bstat,h=audit.aggregate(q,effects,len(SEEDS),PAIRS)
        np.testing.assert_array_equal(g,h)
        record=dict(design=spec,practice=source,servo=coef,groups=g.tolist(),
                    after=dict(gap=gap,model=readings),before=a,effects=bstat,large_changes=hits)
        (out/(k+".json")).write_text(json.dumps(record,allow_nan=False,indent=1)+"\n")
        np.savez_compressed(out/(k+".npz"),spec=spec,practice=source,seeds=SEEDS,
            **{name:np.stack(rows) for name,rows in saved[k].items()},
            **{s:q[s] for s in ("task","scene","call","cell")})
        print(k,"contact",{v:round(a[v]["all"]["mean"],4) for v in OBS},flush=True)
        print(k,"displacement",{v:round(bstat[v]["grip"]["mean"],4) for v in MOVES},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("phase",choices=("plan","pilot","source","held"))
    args=parser.parse_args()
    run(args.root,args.phase)
