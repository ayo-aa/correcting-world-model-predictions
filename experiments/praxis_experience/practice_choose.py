"""Choose how to practice before seeing the intended future objectives.

For each assigned state, carry out the recorded proposal and one intervention.
The selector chooses the intervention before seeing either result. Compare
uncertainty in the selected movement with estimated uncertainty reduction
across seven other movements. A selector with a fixed observation-noise model
uses no measurement values. A bootstrap of the actual residuals responds to
what the robot measured previously. All use the same number of observations.
"""
from __future__ import annotations

import numpy as np

from practice_effect import RIDGE, difference, measure, solve

SEEDS = (67391,25123,36403,52474,180543,14081,77601,323062)
SELECTION = ("random","reach","geometry","uncertainty","transfer")
NOISE = 1.
COUNT = 20
BLOCK = 30
PAIRS = 510


def split(n,seed,pairs=PAIRS):
    """Pair at one state or spread the same measurements over two states."""
    if not 0<2*pairs<=n:
        raise ValueError("Need twice as many training points as pairs")
    q = np.random.default_rng([seed,1])
    order = q.permutation(n)[:2*pairs]
    choices = q.integers(1,9,size=pairs)
    return order[:pairs],order[pairs:],choices


def benefit(variation,noise=NOISE):
    """Trace reduction in the other predictions under noisy linear conditioning.

    Variation has axes state, intervention, predicted coordinates and factors.
    Each output covariance equals the corresponding matrix times its transpose.
    The low-rank calculation agrees with conditioning the full covariance.
    """
    a = np.asarray(variation,dtype=float)
    if (a.ndim!=4 or a.shape[1]<2 or noise<=0. or not np.isfinite(a).all()):
        raise ValueError("A finite prediction ensemble and positive noise are required")
    gram = np.einsum("baci,bacj->baij",a,a)
    other = gram.sum(1,keepdims=True)-gram
    eye = np.eye(gram.shape[-1])
    reduced = eye-np.linalg.inv(eye+gram/noise**2)
    reduction = (other*reduced).sum((2,3))/(a.shape[1]-1)
    variance = np.trace(gram,axis1=2,axis2=3)
    return np.maximum(0.,reduction),np.maximum(0.,variance)


def explain(x,y,observed,seed,geometry=False):
    """Return factors for the spread of fitted responses across training samples."""
    q = np.random.default_rng([seed,2])
    p = x.shape[-1]
    if geometry:
        # Integrate uncertainty under fixed homoscedastic noise. This depends
        # only on the commanded paths and the starting observations.
        f = x.reshape(-1,p)
        v = np.einsum("ni,nj->ij",f,f)+RIDGE*np.eye(p)
        return np.linalg.solve(np.linalg.cholesky(v).T,np.eye(p))
    w = q.exponential(size=(len(x),COUNT)).T
    fits = np.stack([solve(x,y,observed,row) for row in w])
    return (fits-fits.mean(0)).T/np.sqrt(COUNT-1.)


def acquire(inputs,labels,encoded,profile,order,random,seed,method,block=BLOCK):
    """Present past observations only to the current choice rule."""
    if (method not in SELECTION or order.shape!=random.shape or block<1 or not len(order)
        or len(np.unique(order))!=len(order) or np.any(random<1) or np.any(random>8)):
        raise ValueError("Invalid sampling plan")
    x = encoded["x"]
    history = np.empty_like(random)
    values = np.zeros((len(order),8))
    for start in range(0,len(order),block):
        sl = slice(start,start+block)
        r = order[sl]
        if method=="random" or start==0:
            history[sl] = random[sl]
            continue
        if method=="reach":
            contrasts = encoded["hand"][r,1:]-encoded["hand"][r,:1]
            score = np.sum(contrasts**2,axis=(2,3,4))
        else:
            prior = order[:start]
            index = history[:start]
            a = np.zeros_like(index)
            z = difference(x,prior,a,index)
            if method=="geometry":
                y,visible = None,None
            else:
                y,visible = measure(inputs,labels,prior,a,index,profile)
            factor = explain(z,y,visible,seed,method=="geometry")
            diff = x[r,1:]-x[r,:1]
            variation = np.einsum("nacp,pk->nack",diff.reshape(len(r),8,-1,x.shape[-1]),factor)
            reduction,uncertainty = benefit(variation)
            score = uncertainty if method=="uncertainty" else reduction
        values[sl] = score
        winner = np.argmax(score,axis=1)+1
        history[sl] = np.where(score.max(1)>1.e-12,winner,random[sl])
    return history,values


def learn(inputs,labels,encoded,profile,order,other,actions,method):
    """Train on the selected pair, the same observations scored independently,
    one observation in each of two states, or two unaltered demonstrations."""
    if (len(np.intersect1d(order,other)) or len(order)!=len(other)
            or len(actions)!=len(order) or len(np.unique(other))!=len(other)):
        raise ValueError("Overlapping or unbalanced training assignments")
    zero = np.zeros_like(actions)
    initial = -np.ones_like(actions)
    assignments = {
        "change": ((order,zero,actions),),
        "endpoints": ((order,initial,zero),(order,initial,actions)),
        "separate": ((order,initial,zero),(other,initial,actions)),
        "routine": ((order,initial,zero),(other,initial,zero)),
    }
    if method not in assignments:
        raise ValueError("Unknown learning target")
    if method=="separate" and actions is None:
        raise ValueError("Supply action assignments")
    pieces = []
    exposures = 0
    for rows,left,right in assignments[method]:
        x = difference(encoded["x"],rows,left,right)
        y,visible = measure(inputs,labels,rows,left,right,profile)
        pieces.append((x,y,visible))
        exposures += len(rows)+int((left>=0).sum())
    if exposures!=2*len(order):
        raise ValueError("Different number of interactions")
    x,y,visible = [np.concatenate(p) for p in zip(*pieces,strict=True)]
    coef = solve(x,y,visible)
    return coef,dict(interactions=exposures,visible=int(visible.sum()),potential=visible.size)
