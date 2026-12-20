"""Combine evidence from two partially informative interactions without access to the assignment."""
from __future__ import annotations

import numpy as np

from drive_sensor import check, WIDTH


def split_assignments():
    """Rows are desired conditions. Columns split the active changes across two episodes."""
    targets = np.arange(12)[:,None]
    masks = np.arange(8)[None,:]
    second = sum(np.where(masks & bit,value,0) for bit,value in (
        (1,4*(targets//4)),(2,targets&1),(4,targets&2)))
    return np.stack((targets-second,second),-1)


SPLIT = split_assignments()
FIRST, LAST = SPLIT[...,0], SPLIT[...,1]
BOTH = (FIRST>0)&(LAST>0)
SCALE = np.array([1000.,1000.,1000.,WIDTH*1000.])
REPS = 16
OPEN = 1
SEED = 289781


def scales(forecast,ordinary):
    """Nominal squared prediction residual in mm plus the specified sensor variance."""
    check(forecast[:,0].shape == ordinary.shape and ordinary.ndim == 4,
          "Expected nominal measurements for all fitting conditions")
    res = (forecast[:,0]-ordinary)*SCALE
    return np.sqrt((res**2).mean((0,1,2))+1.)


def log_scores(measurements,forecasts,sigma,eps):
    """Produce [source, local condition, noise, movement, hypothesis] log likelihoods.

    Never use a condition label to generate the response estimate. The second axis
    indexes the measured data. A complete independent sweep of the twelve models
    appears on the final dimension.
    """
    n=len(measurements)
    check(measurements.shape == forecasts.shape == (n,12,5,12,4)
          and eps.shape[0:2]==(n,12) and eps.shape[3:]==(1,12,4)
          and np.shape(sigma)==(4,) and np.all(sigma>0), "Invalid prediction bank or paired noise")
    # An equivalent quadratic expansion avoids materializing a 7-D array.
    baseline = forecasts[:,0:1,0:1,:1,:]
    prediction = ((forecasts-baseline)*SCALE/sigma).reshape(n,12,5,-1)
    obs = ((measurements-baseline)*SCALE)[:,:,None]
    obs = ((obs+eps)/sigma).reshape(n,12,len(eps[0,0]),5,-1)
    scores = (np.einsum("nbsal,nhal->nbsah",obs,prediction)
             -.5*np.sum(prediction**2,-1).transpose(0,2,1)[:,None,None])
    check(np.isfinite(scores).all(),"Nonfinite local log scores")
    return scores-scores.max(-1,keepdims=True)


def probability(scores):
    a = np.exp(scores-scores.max(-1,keepdims=True))
    return a/a.sum(-1,keepdims=True)


def planned_second(initial,forecasts,sigma):
    """Highest expected squared separation of candidate sensor readings."""
    weights = probability(initial)
    centered = (forecasts - forecasts.mean(1,keepdims=True))*SCALE/sigma
    centered = centered.reshape(len(forecasts),12,5,-1)
    mean = np.einsum("nbsh,nhak->nbsak",weights,centered)
    avg_sq = np.einsum("nbsh,nha->nbsa",weights,(centered**2).sum(-1))
    return (avg_sq-(mean**2).sum(-1)).argmax(-1)


def local_accuracy(score):
    return float((score.argmax(-1)==np.arange(12)[None,:,None]).mean())


def choose_fixed(p,q):
    acc = np.array([[local_accuracy(p[...,i,:]+q[...,j,:]) for j in range(5)] for i in range(5)])
    return tuple(map(int,np.unravel_index(acc.argmax(),acc.shape))),acc


def sample_scores(measurements,forecasts,sigma,seed,reps=REPS,clean=False):
    gen = np.random.default_rng(seed)
    shape = (len(measurements),12,1 if clean else reps,1,12,4)
    for _ in range(2):
        eps = np.zeros(shape) if clean else gen.normal(size=shape)
        yield log_scores(measurements,forecasts,sigma,eps)


def posterior(a,b):
    """Compare all candidate targets after marginalizing over the unknown assignment."""
    # Each assignment has probability 1/8. The constant cancels for all candidates.
    check(a.shape[-1]==b.shape[-1]==12, "Expected one score per mechanism")
    z = a[...,FIRST]+b[...,LAST]
    return probability(np.logaddexp.reduce(z,axis=-1))


def decisions(local,controls=False):
    """Return probability of every action, preserving paired layouts, settings and assignments."""
    check(local.shape[:2] == (24,12) and local.ndim==4 and local.shape[-1]==12,
          "Expected 12 lift and 12 tray sources with independent draws")
    a,b = local[:12],local[12:]
    check(np.isfinite(a).all() and np.isfinite(b).all(),"Invalid source evidence")
    pa = posterior(a,np.zeros_like(a))[:,None,FIRST]
    pb = posterior(np.zeros_like(b),b)[None,:,LAST]
    take = np.eye(13)
    combined = []
    both = []
    # Chunk by physical setting. This leaves each independent source and each
    # repeated noise draw paired for every comparison.
    for j in range(12):
        x = a[:,None,FIRST[j]]
        y = b[None,:,LAST[j]]
        chosen = posterior(x,y).argmax(-1)
        combined.append(take[chosen].mean(-2))
        if controls:
            left, right = pa[:,:,j], pb[:,:,j]
            whole = np.where(left.max(-1)>right.max(-1),left.argmax(-1),right.argmax(-1))
            both.append(take[whole].mean(-2))
    out = dict(combined=np.stack(combined,2))
    if controls:
        shape = out["combined"].shape
        for name,weights in (("first",pa),("recent",pb),("recent_direct",b[None,:,LAST])):
            out[name] = np.broadcast_to(take[weights.argmax(-1)].mean(-2),shape).copy()
        out["whole"] = np.stack(both,2)
        out["independent"] = np.broadcast_to(out["combined"].mean((2,3),keepdims=True),shape).copy()
    return out


def constants(fixed):
    take = np.eye(13)
    shape = (12,12,12,8,13)
    check(0<=fixed<13,"Invalid preselected constant policy")
    return {k:np.broadcast_to(take[j],shape).copy() for k,j in
            (("original",0),("robust",12),("fixed",fixed),
             ("informed",np.arange(12)[:,None]))}


def evidence(pred,measured,sigma,selected,clean=False):
    out,diagnostic = {},{}
    for name,forecast in pred.items():
        u,v = sample_scores(measured,forecast,sigma[name],SEED+1,clean=clean)
        diagnostic[name] = dict(local=[local_accuracy(u[...,i,:]) for i in range(5)])
        if name!="gru":
            out[name] = decisions(u[...,OPEN,:])["combined"]
            continue
        out.update(decisions(u[...,OPEN,:],True))
        routine = u[...,0,:]
        next_action = planned_second(routine,forecast,sigma[name])
        second = np.take_along_axis(v,next_action[...,None,None],axis=3).squeeze(3)
        more = {"routine":routine, "adaptive":routine+second,
                "fixed_pair":u[...,selected[0],:]+v[...,selected[1],:],
                "routine_full":routine+v[...,OPEN,:]}
        for i,kind in ((2,"triangle"),(3,"pulses"),(4,"stationary")):
            more[kind] = u[...,i,:]
        diagnostic[name].update(adaptive_seconds=np.bincount(next_action.ravel(),minlength=5).tolist(),
                                local_pairs={k:local_accuracy(s) for k,s in more.items()})
        for other, scores in more.items():
            out[other] = decisions(scores)["combined"]
    return out,diagnostic


def accuracy(actions):
    expected = np.arange(12)[:,None]
    answer = {}
    for name,arr in actions.items():
        if arr[...,12].max()>0.:
            continue
        check(arr.shape==(12,12,12,8,13) and (arr>=0.).all() and np.allclose(arr.sum(-1),1.),
              "Invalid distribution of decisions")
        mass = arr.mean((0,1))[...,:12]
        answer[name] = {}
        for key,fn in (("joint",lambda k:k),("delay",lambda k:k//4),
                       ("close",lambda k:k&1),("open",lambda k:k&2)):
            match = fn(expected)==fn(np.arange(12))
            correct = (mass*match[:,None,:]).sum(-1)
            answer[name][key] = dict(full=float(correct.mean()),both=float(correct[BOTH].mean()))
    return answer
