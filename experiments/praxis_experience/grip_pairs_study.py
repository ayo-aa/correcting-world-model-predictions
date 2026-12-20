"""Can two camera observations teach a model which changes matter?

Offer one matched pair in each of 510 practice states. Evaluate both
movements from each of six previously unexecuted arm paths. Keep two
metrics distinct. One scores probability of an effect exceeding 5 mm. The
other scores the predicted three-dimensional difference in millimeters.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

import finger_study as f
import grip_pairs as learn
from motion_sensitivity import vector
from partial_execution import sha

SEEDS=f.SEEDS
VIEWS=("geometry","video")
REFERENCE=("none","all","base","fall","gate")
FITS=("direct","joint","mixture","medoid","selective")
MOVES=learn.RULES+("endpoints",)+tuple(v+"-"+k for v in VIEWS for k in FITS)
EVENTS=REFERENCE+VIEWS
TESTS=tuple(("geometry",v) for v in EVENTS if v!="geometry")
PAIRS=tuple(("geometry-medoid",v) for v in MOVES if v!="geometry-medoid")+(
       ("geometry-direct","endpoints"),("geometry-direct","geometry-joint"),
       ("geometry-direct","video-direct"),("geometry-mixture","video-mixture"),
       ("geometry-direct","still"),("geometry-selective","still"))
FILES=("grip_pairs.py","grip_pairs_study.py","continuation_learning.py","motion_learner.py",
       "motion_baseline.py","motion_sensitivity.py","sensor_pairs.py","grasp_score.py")


def plan(root):
    out=root/"feedback/pair-response"
    out.mkdir(exist_ok=True,parents=True)
    spec=dict(source=f.plan(root),files={v:sha(Path(__file__).with_name(v)) for v in FILES},
        seeds=SEEDS,pairs=learn.ACTIONS.tolist(),trees=learn.TREES,count=learn.N,limit=learn.LIMIT,
        methods=MOVES,comparisons=PAIRS,tests=TESTS,draws=f.audit.DRAWS,
        exposure="Randomly choose 510 states without replacement. Rotate among low, medium, full and "
                 "timing pairs in a random balanced order. One camera reading per executed action. "
                 "An unusable reading on either action removes the pair for every fitting method.",
        primary="At small changes, score a prediction of separation exceeding 5 mm against the rate "
                "observed for earlier small changes. Compare predicted 3D effect under the medoid of "
                "four physical rules with no effect and under direct regression with joint regression.",
        controls="Learn separate endpoints, both endpoints with the same inputs, the vector difference, "
                 "and which of four physical predictions best explains the observation. Compare adding "
                 "the original video. A rule change must save at least 2 mm in the training example.",
        alternative="Use a held arm movement in both grip settings. Given a signed coordinate direction "
                    "after prediction, measure progress relative to uniform choice between the grips. "
                    "Average equally over the six signed axes. No episode success or reward is involved.",
        inference="Aggregate six matched arms, then positions within scene, then scenes within task. "
                  "Bootstrap training assignments and paired layouts or held tasks. Require all held "
                  "tasks before evaluation. Both source tasks are exploratory.")
    path=out/"design.json"
    text=json.dumps(spec,sort_keys=True,indent=2)+"\n"
    if not path.exists():
        path.write_text(text)
    if path.read_text()!=text:
        raise ValueError("Changed matched camera study")
    return sha(path)


def event_score(truth,prob):
    if (truth.shape!=prob.shape or not np.isfinite(prob).all() or truth.dtype!=bool
            or np.any((prob< -1.e-8)|(prob>1.+1.e-8))):
        raise ValueError("Match probability and observed event")
    hit=prob>=.5
    return dict(brier=((prob-truth.astype(float))**2).mean(1),base=truth.mean(1),
                expected=prob.mean(1),tp=(truth&hit).mean(1),fp=(~truth&hit).mean(1),
                fn=(truth&~hit).mean(1),tn=(~truth&~hit).mean(1))


def mm(x):
    return np.linalg.norm(x,axis=-1)


def estimate_score(y,p):
    if y.shape!=p.shape or y.shape[1:]!=(6,3) or not np.isfinite(p).all():
        raise ValueError("Expected six finite XYZ effects")
    error=mm(p-y)
    large=mm(y)>learn.LIMIT
    maximum=.5*np.abs(y)
    # The gain for each negative axis is the same after reversing both
    # the direction and the choice. A tie has the uniform policy's gain.
    gain=.5*y*np.sign(p)
    return dict(error=error.mean(1),squared=(error*error).mean(1),maximum=maximum.mean((1,2)),
                progress=gain.mean((1,2)),gap=(maximum-gain).mean((1,2)),
                high=(error*large).mean(1),low=(error*~large).mean(1),
                active=large.mean(1),predicted=mm(p).mean(1))


def observations(q,tests,train,camera,seeds=SEEDS,trees=learn.TREES):
    """Read two camera measurements at each selected state, with no simulator labels."""
    if (set(q["split"])!={"train"} or len(q["task"])!=1020
            or any(set(x["scene"])&set(q["scene"]) for x in tests.values())):
        raise ValueError("Source scene or exposure mismatch")
    menus={n:learn.inputs(f.audit.proposal(x)) for n,x in tests.items()}
    probabilities={n:{} for n in tests}
    predictions={n:{} for n in tests}
    evidence=[]
    for n,menu in menus.items():
        for i,k in enumerate(learn.RULES):
            predictions[n][k]=[menu.alternative[:,:,i]]
        a=probabilities[n]
        a["none"]=[np.zeros_like(menu.orientation)]
        a["all"]=[np.ones_like(menu.orientation)]
        for k in ("gate","fall"):
            a[k]=[(mm(predictions[n][k][0])>learn.LIMIT).astype(float)]
    for seed in seeds:
        r,_,j=learn.assignments(len(q["task"]),seed)
        ids,kind,y=learn.read(camera,r,j)
        accepted=np.isin(r,ids)
        evidence.append(np.column_stack([r,j,accepted]))
        w=f.weights(q["task"],q["scene"],ids)
        event=mm(y[:,1]-y[:,0])>learn.LIMIT
        baseline=learn.endpoints(train,ids,kind,y,w,menus,seed,trees)
        for key,values in baseline.items():
            predictions[key]["endpoints"] = predictions[key].get("endpoints",[])+[values]
            use=kind==(0 if key=="small" else 2)
            rate=np.average(event[use],weights=w[use])
            probabilities[key].setdefault("base",[]).append(np.full(values.shape[:2],rate))
        for view in VIEWS:
            forecast=learn.fit(train,ids,kind,y,w,menus,seed,view,trees)
            for name,vals in forecast.items():
                probabilities[name].setdefault(view,[]).append(vals["probability"])
                for method in FITS:
                    predictions[name].setdefault(view+"-"+method,[]).append(vals[method])
        print("Assigned",seed,len(ids),"of",len(r),flush=True)
    return predictions,probabilities,np.stack(evidence)


def run(root,phase):
    spec=plan(root)
    print("Pair response",spec,flush=True)
    if phase=="plan":
        return
    _,_,x=f.data(root,phase)
    if phase=="held" and (len(x["scene"])!=384 or len(set(x["task"]))!=16):
        raise ValueError("Finish held evaluations")
    tests={"small":f.gentle_data.dataset(root,phase,x),"large":x}
    b,z=f.design.training(root,64)
    inputs=learn.inputs(f.audit.proposal(b))
    pred,prob,actions=observations(b,tests,inputs,z)
    out=root/"feedback/pair-response"/phase
    out.mkdir(parents=True,exist_ok=True)
    for label,q in tests.items():
        a,p=prob[label],pred[label]
        if set(a)!=set(EVENTS) or set(p)!=set(MOVES):
            raise ValueError("Missing estimator")
        truth=vector(q["displacement"])
        active=mm(truth)>learn.LIMIT
        score={n:[estimate_score(truth,y) for y in vals] for n,vals in p.items()}
        risks={n:[event_score(active,y) for y in vals] for n,vals in a.items()}
        effects,g=f.audit.aggregate(q,score,len(SEEDS),PAIRS)
        events,h=f.audit.aggregate(q,risks,len(SEEDS),TESTS)
        np.testing.assert_array_equal(g,h)
        output=dict(design=spec,units=g.tolist(),accepted=actions[:,:,2].sum(1).astype(int).tolist(),
                    effects=effects,events=events)
        (out/(label+".json")).write_text(json.dumps(output,allow_nan=False,indent=1)+"\n")
        np.savez_compressed(out/(label+".npz"),design=spec,assignments=actions,seeds=SEEDS,
            **{"prob_"+n:np.stack(v) for n,v in a.items()},
            **{"move_"+n:np.stack(v) for n,v in p.items()},
            **{k:q[k] for k in ("task","scene","cell","call")})
        print(label,"Brier",{k:round(events[k]["brier"]["mean"],4) for k in EVENTS})
        print(label,"motion",{k:round(effects[k]["error"]["mean"],4) for k in MOVES})


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("phase",choices=("plan","pilot","source","held"))
    args=ap.parse_args()
    run(args.root,args.phase)
