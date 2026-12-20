"""Supplementary distance-based writing with validation-only calibration.

The frozen GRU observer produces every current and stored 14-number estimate.
Two predeclared metrics compare those estimates at write time. The locked GRU
reader supplies the primary comparison. A shared-scale reader supplies a
secondary factorial comparison. This executable reads sensor windows and
frozen forecasts; it never loads task-continuation outcomes.
"""
from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path
import time

import numpy as np
import torch

import joint_corpus as corpus
import joint_model as observer
import joint_match as matcher
import bounded_inputs as inputs
import bounded_store as store
import bounded_predict as reader
import bounded_forecasts as forecasts
import bounded_stream as stream
from bounded_stats import Paired
from collect_response import sha
from joint_response import require

HERE = Path(__file__).resolve().parent
SEED = 3810621
NOISE_SEED = 3810622
NOISE = .001
SHRINKAGE = .1
BANKS_PER_WIDTH = 4096
STANDARD = np.r_[np.full(7,.012),np.full(7,.5)]
NAMES = ("diagonal", "shrinkage")
FILES = ("bounded_distance.py", "joint_corpus.py", "joint_model.py", "joint_match.py",
         "bounded_store.py", "bounded_inputs.py", "bounded_stream.py", "bounded_predict.py",
         "bounded_forecasts.py", "bounded_stats.py", "joint_identify.py", "joint_scales.py",
         "joint_prefix.py", "joint_mixture.py", "collect_response.py")
DESIGN = dict(
    status="Supplementary comparison specified after the original recognition results were available.",
    calibration="Only joint-corpus-select-v1; first 256 arms fit covariance, last 256 calibrate thresholds.",
    noise_rad=NOISE, noise_seed=NOISE_SEED, seed=SEED, replicates_per_movement=3,
    covariance="Zero-centered cross-task same-arm difference second moment, standardized by .012 rad and .5 damping.",
    metrics=["diagonal", "90% full covariance plus 10% diagonal covariance"],
    ridge="1e-6 times the mean diagonal variance, added to every diagonal entry.",
    candidate_banks="4096 banks at each width 1 through 8; balanced same-arm and independent labels; distinct arms within each bank.",
    tasks="Every candidate movement uses a different actual task from the current movement for both labels.",
    threshold="One fixed nearest-key threshold per metric maximizes correct identity or novel classification; ties choose the smaller threshold.",
    selection="Both predeclared metrics are reported. The bounded histories select no metric, threshold or noise scale.",
    writer="Refresh nearest occupied slot at or below threshold; otherwise evict least visited, oldest on ties.",
    readers="Primary frozen three-GRU matcher; secondary locked shared-scale likelihood. Both blend with the same two-sample local estimate.",
    scoring="All 648 paired histories; exact, drift, unrelated, recent and ordinary sensor forecasts. No task-continuation outputs.",
    bootstrap="20000 paired-history replicates plus crossed target-layout sensitivity; fixed tasks and trained networks.",
)


def metrics(keys):
    """Fit both 14-dimensional precision matrices from [arms,4,3,2,7] keys."""
    a = np.asarray(keys,dtype=float)
    require(a.ndim == 5 and a.shape[1:] == (4,3,2,7) and len(a)>1 and np.isfinite(a).all(),
            "Expected finite cross-task calibration keys.")
    a = a.reshape(len(a),4,3,14)/STANDARD
    differences = []
    for i in range(4):
        for j in range(i+1,4):
            differences.append((a[:,i,:,None]-a[:,j,None,:]).reshape(-1,14))
    d = np.concatenate(differences)
    covariance = d.T@d/len(d)
    diagonal = np.diag(np.diag(covariance))
    ridge = max(float(np.trace(covariance)/14)*1e-6,np.finfo(float).eps)
    result = {}
    for name,c in (("diagonal",diagonal), ("shrinkage",(1-SHRINKAGE)*covariance+SHRINKAGE*diagonal)):
        c = c+ridge*np.eye(14)
        precision = np.linalg.inv(c)/STANDARD[:,None]/STANDARD[None,:]
        require(np.isfinite(precision).all() and np.linalg.eigvalsh(c).min()>0,"Invalid covariance.")
        result[name] = precision
    return result,dict(covariance=covariance.tolist(),ridge=ridge,differences=len(d),arms=len(a))


def distances(current, memories, precision):
    """Return mean squared Mahalanobis distances [N,width]."""
    current,memories,precision = (np.asarray(x,dtype=float) for x in (current,memories,precision))
    require(current.ndim==3 and current.shape[1:]==(2,7) and memories.ndim==4
            and memories.shape[0]==len(current) and memories.shape[2:]==(2,7)
            and precision.shape==(14,14) and all(np.isfinite(x).all() for x in (current,memories,precision)),
            "Invalid estimate or metric shape.")
    delta = memories.reshape(len(current),-1,14)-current.reshape(len(current),1,14)
    return np.maximum(np.einsum("nwi,ij,nwj->nw",delta,precision,delta)/14,0.)


def banks(keys,tasks,*,width,n,seed):
    """Create balanced validation banks. Identities leave this function as labels only."""
    keys,tasks = np.asarray(keys),np.asarray(tasks)
    arms,moves,reps = keys.shape[:3]
    require(keys.shape==(arms,4,3,2,7) and tasks.shape==(arms,4) and arms>width
            and 1<=width<=8 and n>0 and n%2==0,"Invalid validation bank design.")
    require(all(len(set(t))==4 for t in tasks),"Each arm needs four distinct actual tasks.")
    rng = np.random.default_rng(seed)
    identity = rng.integers(arms,size=n)
    movement = rng.integers(moves,size=n)
    positive = np.arange(n)%2==0
    rng.shuffle(positive)
    target = rng.integers(width,size=n)
    target[~positive] = -1
    candidate = np.empty((n,width),int)
    for i,arm in enumerate(identity):
        pool = np.delete(np.arange(arms),arm)
        candidate[i] = rng.choice(pool,width,replace=False)
        if positive[i]:
            candidate[i,target[i]] = arm
    valid = tasks[candidate] != tasks[identity,movement,None,None]
    choice = np.where(valid,rng.random(valid.shape),-1.).argmax(-1)
    source_rep = rng.integers(reps,size=(n,width))
    query_rep = rng.integers(reps,size=n)
    query = keys[identity,movement,query_rep]
    candidates = keys[candidate,choice,source_rep]
    require(np.all(tasks[candidate,choice]!=tasks[identity,movement,None]),"Task matching failed.")
    return query,candidates,positive,target,dict(query_arm=identity,candidate_arm=candidate,
                                                query_move=movement,candidate_move=choice)


def threshold(nearest,positive,correct):
    """Minimize balanced multiclass error using a single threshold; reject exact ties in objective."""
    d,y,c = np.asarray(nearest,float),np.asarray(positive,bool),np.asarray(correct,bool)
    require(d.ndim==1 and d.shape==y.shape==c.shape and len(d)>0 and np.isfinite(d).all()
            and (d>=0).all() and y.any() and (~y).any() and not (c&~y).any(),"Invalid calibration labels.")
    order = np.argsort(d,kind="stable")
    unique,starts,counts = np.unique(d[order],return_index=True,return_counts=True)
    # Rejecting everything correctly classifies every novel query. Accepting
    # a wrong positive remains an error; accepting a negative loses one point.
    gain = np.where(c,1.,np.where(y,0.,-1.))
    totals = int((~y).sum())+np.cumsum(np.add.reduceat(gain[order],starts))
    scores = np.r_[int((~y).sum()),totals]
    at = int(scores.argmax())
    value = float(np.nextafter(unique[0],-np.inf) if at==0 else unique[at-1])
    accept = d<=value
    return value,dict(n=len(d),correct=int(((accept&c)|(~accept&~y)).sum()),
                      return_n=int(y.sum()),correct_returns=int((accept&c).sum()),
                      wrong_returns=int((accept&y&~c).sum()),novel_n=int((~y).sum()),
                      novel_false_accepts=int((accept&~y).sum()),threshold=value)


def calibrate(base):
    """Finish validation-only fitting before accessing the bounded history observations."""
    u,y = corpus.read(base/"runs","select")
    require(len(u)==512,"Expected the locked 512-arm validation corpus.")
    tasks = np.full(u.shape[:2],-1,int)
    for entry,index in corpus.plan(base/"runs","select")[1]:
        tasks[tuple(index.T)] = corpus.GROUPS["train"].index(entry["task"])
    nets = observer.load(base/"fit-joint-cpu","gru")
    rng = np.random.default_rng(NOISE_SEED)
    encoded = []
    for _ in range(3):
        measured = y.copy()
        measured[:,:,1:] += rng.normal(0.,NOISE,measured[:,:,1:].shape)
        encoded.append(observer.infer(nets,u,measured))
    keys = np.stack(encoded,axis=2).astype(float)
    precision,description = metrics(keys[:256])
    samples = {name:[[],[],[]] for name in NAMES}
    for width in range(1,9):
        q,m,positive,target,_ = banks(keys[256:],tasks[256:],width=width,n=BANKS_PER_WIDTH,seed=SEED+width)
        for name in NAMES:
            d = distances(q,m,precision[name])
            near = d.argmin(1)
            samples[name][0].append(d[np.arange(len(d)),near])
            samples[name][1].append(positive)
            samples[name][2].append(positive&(near==target))
    result = {}
    for name in NAMES:
        t,report = threshold(*(np.concatenate(a) for a in samples[name]))
        result[name] = dict(precision=precision[name].tolist(),threshold=t,calibration=report)
    return dict(format="bounded-distance-calibration-v1",design=DESIGN,metrics=result,
                covariance=description,fit_arms=[0,256],threshold_arms=[256,512],
                sources={k:sha(base/k/"complete.json") for k in ("fit-joint-cpu","runs/joint-corpus-select-v1")},
                programs={k:sha(HERE/k) for k in FILES})


def distance_store(encoded,precision,cutoff,slots=8):
    """Write current estimates causally using the original frequency/age eviction rule."""
    a = np.asarray(encoded,float)
    require(a.ndim==4 and a.shape[2:]==(2,7) and 1<=slots<=a.shape[1]<=127
            and np.isfinite(a).all() and np.isfinite(cutoff),"Invalid estimate stream.")
    n,steps = a.shape[:2]
    value = np.zeros((n,slots,2,7))
    count = np.zeros((n,slots),np.int8)
    times = np.full((n,slots),-1,np.int8)
    trace = np.zeros((n,steps),bool)
    for t in range(steps):
        p = None
        if t:
            width = min(t,slots)
            d = distances(a[:,t],value[:,:width],precision)
            d[count[:,:width]==0] = np.inf
            nearest = d.argmin(1)
            merge = d[np.arange(n),nearest]<=cutoff
            p = np.zeros((n,width+1))
            p[np.arange(n),np.where(merge,nearest,width)] = 1.
            trace[:,t] = merge
        store.write(value,count,times,a[:,t],t,p)
    return (value,count,times),trace


def json_write(path,value):
    path.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+"\n")


def evaluate(base,out,calibration,replicates=20000):
    """Evaluate frozen choices. Privileged labels first appear in the scoring section."""
    require(calibration["programs"]=={k:sha(HERE/k) for k in FILES},"Calibration code changed.")
    store.sealed(base)
    original,diag,archive = forecasts.read(base)
    design = stream.design()
    paired = Paired(design["goal"],replicates=replicates)
    encoded = archive.reshape(1296,20,2,7)
    u,y,z = inputs.load(base,"query")
    x,observed = u[:,:,:3].copy(),y[:,:,:3].copy()
    local = original["local"][:,:,0]
    nets = matcher.load(base,base/"fit-match-v2")
    assigned,details,stored = {},{},{}
    for name in NAMES:
        config = calibration["metrics"][name]
        bank,trace = distance_store(encoded,np.array(config["precision"]),config["threshold"])
        target = out/(name+".npz")
        np.savez_compressed(target,values=bank[0],count=bank[1],times=bank[2],merges=trace)
        stored[name] = dict(file=target.name,sha=sha(target),merges=int(trace.sum()),
                            bytes_per_bank=sum(a.nbytes//len(a) for a in bank))
        for suffix,rule in (("","learned"),("_physical","scales")):
            label = name+suffix
            theta,p = reader.lookup(nets,x,observed,local,bank,rule)
            assigned[label] = theta
            details["p_"+label] = p
            details["t_"+label] = bank[2]
            details["count_"+label] = bank[1]
    np.savez_compressed(out/"assigned.npz",**assigned)
    np.savez_compressed(out/"records.npz",**details)
    # Only scoring accesses true source identities and the ten future sensor states.
    labels = forecasts.origins(design)
    methods = ("local","learned","learned_read","physical_read","scales","fifo","archive")
    reference = {name:original[name] for name in methods}
    all_estimates = dict(**reference,**assigned)
    all_diag = dict(**diag,**details)
    recognition = {name:forecasts.recognition(name,all_diag,labels,paired)
                   for name in all_estimates if name!="local"}
    loss = {name:forecasts.prediction_loss(u,z,value) for name,value in all_estimates.items()}
    directed = {name:forecasts.direction(value) for name,value in loss.items()}
    groups = {}
    for section,columns in forecasts.SECTIONS.items():
        group = dict(error_mrad={name:float(value[:,columns].mean()) for name,value in directed.items()},
                     comparisons={},recognition_comparisons={})
        pending, destinations = [], []
        def enqueue(delta, target, key):
            pending.append(delta)
            destinations.append((target,key))
        for name in assigned:
            comparisons = ("local","learned","learned_read") if not name.endswith("_physical") else (
                "local","scales","physical_read")
            group["comparisons"][name] = {}
            for comparator in comparisons:
                enqueue(directed[comparator]-directed[name],group["comparisons"][name],comparator)
            if section in ("exact","drift"):
                other = forecasts.direction(loss[name],other=True)
                enqueue(other-directed[name],group["comparisons"][name],"replaced_minus_matched")
                enqueue(other-directed["local"],group["comparisons"][name],"replaced_minus_local")
                group.setdefault("replaced_error_mrad",{})[name] = float(other[:,columns].mean())
        # Paired intervals also compare recognition and false acceptance directly.
        for name in assigned:
            reference_name = "physical_read" if name.endswith("_physical") else "learned"
            for signal in ("accept","correct_origin","wrong_origin","survival"):
                values = []
                for method in (name,reference_name):
                    p,t = all_diag["p_"+method],all_diag["t_"+method].reshape(648,1,2,-1)
                    real = np.take_along_axis(labels,np.maximum(t,0),axis=-1)&(t>=0)
                    accepted = p[...,-1]<.5
                    correct = accepted&np.take_along_axis(real,p[...,:-1].argmax(-1)[...,None],axis=-1)[...,0]
                    v = {"accept":accepted,"correct_origin":correct,"wrong_origin":accepted&~correct,
                         "survival":real.any(-1)}[signal]
                    values.append(forecasts.direction(v))
                enqueue(values[0]-values[1],group["recognition_comparisons"].setdefault(name,{}),signal)
        summaries = paired.summarize(np.stack(pending,axis=-1),columns)
        for (target,key),summary in zip(destinations,summaries,strict=True):
            target[key] = summary
        groups[section] = group
        print(section,group["error_mrad"],flush=True)
    report = dict(format="bounded-distance-v1",design=DESIGN,reference=forecasts.REFERENCE,
                  calibration=sha(out/"calibration.json"),programs=calibration["programs"],
                  stores=stored,assigned=sha(out/"assigned.npz"),records=sha(out/"records.npz"),
                  recognition=recognition,groups=groups,replicates=replicates,
                  notes=["Positive forecast differences indicate lower error for the distance control unless the comparison name states replaced-minus-local.",
                         "Drift correct_origin means retrieval of the preceding nearby setting; drift is a physically changed setting.",
                         "Exact and drift comparisons use each arm's matching history. Recent, unrelated and ordinary average both histories.",
                         "Recognition counts include both histories for shared controls; bootstrap means average their paired values.",
                         "The frozen source encoder previously saw these calibration layouts. Arm settings and layouts are disjoint from the bounded evaluation.",
                         "Calibration reuses the matcher's validation corpus. This is a supplementary development comparison of writing rules.",
                         "No task success, retention or continuation labels are read by this executable."])
    json_write(out/"complete.json",report)
    return report


def run(base,out,replicates=20000):
    torch.set_num_threads(1)
    require(not out.exists() and replicates>=2,"Use a new output folder and at least two bootstrap draws.")
    start = time.monotonic()
    result = calibrate(base)
    out.mkdir(parents=True)
    json_write(out/"calibration.json",result)
    print("FROZEN_CALIBRATION",sha(out/"calibration.json"),
          {name:result["metrics"][name]["calibration"] for name in NAMES},flush=True)
    report = evaluate(base,out,result,replicates)
    print("COMPLETE",sha(out/"complete.json"),"seconds",time.monotonic()-start,flush=True)
    return report


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--replicates",type=int,default=20000)
    run(**vars(p.parse_args()))
