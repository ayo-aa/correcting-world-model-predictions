"""Compare the same number of earlier measurements on action-specific transfer.

The two training tasks supply development results. Other tasks become
available to this program only when the entire 108-call corpus is present.
Predictions for each pair share the initial cameras and the proposed video.
Each entry changes only the movement to be executed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import numpy as np

from contrast_practice import MODES, STEPS, freeze, sha
from cross_score import PAIRS as ACTION_PAIRS
from practice_observations import gather, separate
from practice_effect import VIEWS, RIDGE, LIMIT, difference, encode, measure, solve
from practice_choose import NOISE, BLOCK, COUNT, PAIRS, SEEDS, SELECTION, split, acquire, learn
from reliability_contrast import plan as reference, read_branches, directed
from reliability_ranking import group_matrix, summarize
from response_score import stable_mix

SAMPLE = (60,180,PAIRS)
BASIC = ("routine","separate","endpoints")
SPECIAL = ("unrelated","handselected","videoselected")
FIXED = tuple("fixed-"+v for v in MODES[1:])
TASKS = SELECTION+BASIC+FIXED+SPECIAL
FILES = ("practice_trial.py","practice_effect.py","practice_choose.py","practice_observations.py",
         "reliability_contrast.py","image_tracks.py","reliability_ranking.py")
METRICS = ("squared","euclidean","gain","maximum","agreement","active","active_error",
           "active_gain","active_max","predicted","true")


def protocol(root):
    folder = root/"practice-results"
    folder.mkdir(exist_ok=True,parents=True)
    spec = dict(code={k:sha(Path(__file__).with_name(k)) for k in FILES},
                parent=reference(root), practice=freeze(root/"practice-design"),
                count=COUNT,block=BLOCK,motions=MODES,seeds=SEEDS,order=SAMPLE,noise=NOISE,
                learned=TASKS,views=VIEWS,ridge=RIDGE,residual_cutoff=LIMIT,
                pairs=ACTION_PAIRS["action"],steps=STEPS,metrics=METRICS,
                scope="Use the 1,021 training decisions in the 64 H100 training episodes. Collect the same "
                "number of earlier interactions in each comparison. Pair at one state or use two different "
                "states. Each saved position is supplied independently. Exposure counts exclude resets.",
                selection="Choose one of eight alternatives before seeing either outcome. All adaptive "
                "selectors start with the same 30 random pairs. Update in groups of 30. Transfer ranks the "
                "expected reduction in ensemble variance across the other seven, assuming one pixel of "
                "measurement noise per coordinate. Geometry observes the design only.",
                feedback="Estimate a linear response of object displacement to motion and release features. "
                "Use relative hand movement, gripper state and current color features. The video version "
                "adds shared simulated future color movement. The fitting labels are measured colors only.",
                primary="Mean squared error of predicted differences between native actions with fixed video "
                "at 510 pairs, 16 tasks excluded from practice. Compare transfer with random practice, both "
                "with video. Check against uncertainty, fixed practice selected using only two source tasks, "
                "geometry, a simple proximity gate and training without the imagined video.",
                secondary="Summarize progress toward a uniform future image direction. Inspect 60 and 180 "
                "pairs and stricter image measurement separately. Compare identical endpoint readings "
                "learned independently with learning their difference. Report unaltered demonstrations.",
                inference="Average paired opportunities and orders within each task. Resample 16 whole tasks. "
                "Neither recorded decisions nor training permutations act as independent experiments.",
                context="Every workflow in this suite uses the same 16 additional tasks. This comparison "
                "tests a fixed plan on those tasks after earlier development on other metrics.")
    text = json.dumps(spec,indent=2,sort_keys=True)+"\n"
    path = folder/"plan.json"
    if not path.exists():
        path.write_text(text)
    if path.read_text()!=text:
        raise ValueError("Changed practice evaluation plan")
    return sha(path)


def fit_one(inputs,labels,designs,profile,seed,levels=SAMPLE,block=BLOCK):
    order,other,random=split(len(inputs["hand"]),seed,max(levels))
    selected = {}
    for view in VIEWS:
        for method in SELECTION:
            z = designs[view]
            act,_ = acquire(inputs,labels,z,profile,order,random,seed,method,block)
            selected[view+"-"+method] = act
    record = {"first":order,"second":other,**selected}
    for view in VIEWS:
        design = designs[view]
        def actions(k):
            if k in FIXED:
                return np.full_like(random,FIXED.index(k)+1)
            if k in ("handselected","videoselected"):
                return selected[k[:-8]+"-transfer"]
            return selected[view+"-"+k] if k in SELECTION else random
        for size in levels:
            a,b=order[:size],other[:size]
            for k in TASKS:
                choice = actions(k)[:size]
                if k=="unrelated":
                    ix=np.random.default_rng([seed,3,size]).permutation(size)
                    y,ok=measure(inputs,labels,a,np.zeros_like(choice),choice,profile)
                    x=difference(design["x"],a,np.zeros_like(choice),choice)
                    beta=solve(x,y[ix],ok[ix])
                    meta = dict(visible=ok.sum(),interactions=size*2)
                else:
                    beta,meta=learn(inputs,labels,design,profile,a,b,choice,k if k in BASIC else "change")
                key = f"{view}-{k}-{size}"
                if not np.isfinite(beta).all() or meta["interactions"]!=2*size:
                    raise ValueError("Invalid fit")
                record[key]=beta
                record["n-"+key]=meta["visible"]
            np.testing.assert_array_equal(record[f"{view}-transfer-{size}"],record[f"{view}-{view}selected-{size}"])
    return record


def train(root,spec,profile,smoke):
    d,stats = gather(root,not smoke)
    inputs,labels,ids = separate(d)
    print("Audited",stats,flush=True)
    models = {v:encode(inputs,profile,v) for v in VIEWS}
    fits = []
    for seed in (SEEDS[:1] if smoke else SEEDS):
        start=time.monotonic()
        size=min(60,len(inputs["hand"])//2)
        fit=fit_one(inputs,labels,models,profile,seed,(size,) if smoke else SAMPLE,
                    min(10,max(1,size//3)) if smoke else BLOCK)
        fits.append(fit)
        print(profile,seed,round(time.monotonic()-start,2),"seconds",flush=True)
    out={k:np.stack([s[k] for s in fits]) for k in fits[0]}
    if not smoke:
        path=root/f"practice-results/practice-{profile}.npz"
        with path.open("xb") as f:
            np.savez_compressed(f,**out,**ids,stats=json.dumps(stats),spec=spec,seeds=SEEDS)
    return out


def query(raw,now,video):
    """Build matched candidate inputs, without access to either outcome."""
    n = len(now)
    arms = raw["commands"].reshape(n,5,18,13)[:,:,:15]
    initial = raw["palm"].reshape(n,5,8)
    for x in (initial,now):
        np.testing.assert_array_equal(x,np.broadcast_to(x[:,:1],x.shape))
    frames=[]
    for a,b in ACTION_PAIRS["action"]:
        np.testing.assert_array_equal(video[:,a],video[:,b])
        # The current implementation uses only the exterior color sensor.
        frames.append(dict(commands=arms[:,[a,b]],hand=initial[:,a],
            now=np.stack([now[:,a],np.zeros_like(now[:,a])],axis=2),
            video=np.stack([video[:,a],np.zeros_like(video[:,a])],axis=3)))
    return {k:np.concatenate([f[k] for f in frames]) for k in frames[0]}


def pair_delta(x):
    return np.concatenate([x[:,b]-x[:,a] for a,b in ACTION_PAIRS["action"]])


def score(guess,truth,active,include):
    if guess.shape!=truth.shape or len(guess)!=2*len(include):
        raise ValueError("Misaligned pairs")
    gain,maximum,credit=directed(guess,truth)
    err=np.linalg.norm(guess-truth,axis=-1)
    mask=np.broadcast_to(np.tile(include,(2,1))[:,None],err.shape)
    def avg(x):
        return ((mask*x).sum((1,2))/mask.sum((1,2))).reshape(2,-1).mean(0)
    values = (err**2,err,gain,maximum,credit,active,active*err,active*gain,active*maximum,
              np.linalg.norm(guess,axis=-1),np.linalg.norm(truth,axis=-1))
    return {k:avg(x) for k,x in zip(METRICS,values,strict=True)}


def forecasts(model,fit,truth,active,include,size):
    def switch(z):
        return z[:,1]-z[:,0]
    raw=model["hand"]
    predictions = {"hand":switch(raw["hand"]),"gate":switch(raw["gate"]),"stationary":np.zeros_like(truth)}
    records = {k:score(v,truth,active,include) for k,v in predictions.items()}
    for view in VIEWS:
        diff=switch(model[view]["x"])
        for method in TASKS:
            k=view+"-"+method
            values=np.einsum("...p,sp->s...",diff,fit[f"{k}-{size}"])
            measured = [score(v,truth,active,include) for v in values]
            records[k]={q:np.mean([d[q] for d in measured],axis=0) for q in METRICS}
    return records


def contrasts(records,fixed):
    data=dict(records)
    for view in VIEWS:
        anchor=view+"-transfer"
        data[view+"-chosen"]=records[view+"-"+fixed[view]]
        pairs=[(anchor,view+"-"+k) for k in (*SELECTION[:-1],*BASIC,"chosen","unrelated")]
        pairs += [(view+"-random",view+"-"+k) for k in BASIC]
        pairs += [(anchor,k) for k in ("hand","gate","stationary")]
        if view=="video":
            pairs += [(anchor,"hand-transfer"),("video-handselected","hand-transfer"),
                      (anchor,"video-handselected"),("hand-videoselected","hand-transfer"),
                      ("video-random","hand-random")]
        for a,b in pairs:
            data[a+"__minus__"+b]={k:data[a][k]-data[b][k] for k in METRICS}
    return data


def evaluate(root,spec,full,smoke):
    raw,now,pred,y,d,include,_ = read_branches(root,full)
    t,s,p = [raw[k][::5] for k in ("task","scene","split")]
    x=query(raw,now,pred)
    truth=pair_delta(y)
    active=np.linalg.norm(pair_delta(d),axis=-1)>5.
    for profile in ((0,) if smoke else (0,1)):
        if smoke:
            fit=train(root,spec,profile,True)
            levels=(fit["first"].shape[1],)
        else:
            path=root/f"practice-results/practice-{profile}.npz"
            with np.load(path,allow_pickle=False) as f:
                if str(f["spec"])!=spec or set(f["scene"])&set(s):
                    raise ValueError("Overlap or wrong training design")
                np.testing.assert_array_equal(f["seeds"],SEEDS)
                fit=dict(f)
            levels=SAMPLE
        model={v:encode(x,profile,v) for v in VIEWS}
        for size in levels:
            estimates=forecasts(model,fit,truth,active,include,size)
            key=p=="source"
            w=stable_mix(t[key],s[key],int(key.sum()))
            fixed={v:min(FIXED,key=lambda k:float((w*estimates[v+"-"+k]["squared"][key]).sum())) for v in VIEWS}
            outcomes=contrasts(estimates,fixed)
            for part in (("source","held") if full else ("source",)):
                ix=p==part
                if full:
                    keys,mix=group_matrix(t[ix],s[ix],t[ix] if part=="held" else s[ix])
                    if (int(ix.sum()),len(keys))!=((96,16) if part=="held" else (12,3)):
                        raise ValueError("Unbalanced tasks")
                else:
                    keys,mix=np.array(["pilot"]),w[None]
                out={k:{metric:v[ix] for metric,v in z.items()} for k,z in outcomes.items()}
                stats=summarize(out,mix,full)
                numbers={k:np.round([stats[k][field][0] for field in ("squared","gain")],4).tolist()
                         for k in ("gate","stationary","video-random","hand-transfer","video-transfer")}
                print(part,profile,size,fixed,numbers,flush=True)
                if full:
                    stem=root/f"practice-results/{part}-{profile}-{size}"
                    meta=dict(spec=spec,level=size,orders=SEEDS,units=keys.tolist(),fixed=fixed,
                              tasks=sorted(set(t[ix].tolist())),scores=stats)
                    stem.with_suffix(".json").write_text(json.dumps(meta,indent=1,allow_nan=False)+"\n")
                    np.savez_compressed(stem.with_suffix(".npz"),task=t[ix],scene=s[ix],
                        spec=spec,metrics=METRICS,**{k:np.stack(list(z.values())) for k,z in out.items()})


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("phase",choices=("plan","smoke","fit","pilot","complete"))
    ap.add_argument("--profile",type=int,choices=(0,1),default=0)
    a=ap.parse_args()
    if a.phase=="smoke":
        evaluate(a.root,"smoke",False,True)
    else:
        spec=protocol(a.root)
        print("Practice study",spec,flush=True)
        if a.phase=="fit":
            train(a.root,spec,a.profile,False)
        elif a.phase in ("pilot","complete"):
            evaluate(a.root,spec,a.phase=="complete",False)
