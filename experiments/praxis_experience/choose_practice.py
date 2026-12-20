"""Acquisition from saved starts with two camera measurements per episode.

The learner may revisit one eligible H100 position per episode. It asks
about a single matched change to the gripper. Alternative scenes and future
goals remain inaccessible. The measured high and low positions are the only
labels. Responses at skipped starts never reach the selector.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

import grip_pairs as g

BLOCK=8
INITIAL=16
TREES=48
NOISE=.10
MODES=("random","fixed","likely","uncertain","transfer","video","mixed","permuted")
ADAPTIVE=MODES[2:]


def order(task,scene,seed):
    """Preserve both task counts in every block, with fresh episode order."""
    unique=np.unique(task)
    if len(unique)!=2 or task.shape!=scene.shape or len(task)!=1020:
        raise ValueError("Use the 64 source training episodes")
    r=np.random.default_rng([seed,719])
    labels=[r.permutation(np.unique(scene[task==k])) for k in unique]
    if any(len(a)!=32 for a in labels):
        raise ValueError("Missing training episodes")
    groups=[np.flatnonzero((task==k)&(scene==v[i]))
            for i in range(32) for k,v in zip(unique,labels,strict=True)]
    np.testing.assert_array_equal(np.sort(np.concatenate(groups)),np.arange(len(task)))
    return groups,r.random(len(task)),r.permutation(BLOCK)


def score(draws):
    """Estimate reduction in variance across all positions in a block.

    Each column describes one eligible state. Covariance with all other
    positions discounts an uncertain action that clarifies only itself.
    """
    if draws.ndim!=2 or draws.shape[0]<2 or not np.isfinite(draws).all():
        raise ValueError("Use several plausible forecasts")
    mu=draws.mean(0)
    d=draws-mu
    cov=np.einsum("ij,ik->jk",d,d)/len(d)
    var=np.diag(cov)
    cross=(cov*cov).sum(1)-var*var
    return mu,var,np.maximum(cross,0.)/(var+NOISE)


def choose(arms,policy,groups,tie,random_slots,history,seed,kind=0):
    if policy not in MODES or len(groups)!=BLOCK or kind not in (0,1,2,3):
        raise ValueError("Unknown selection rule")
    rows=np.concatenate(groups)
    x=arms.features("video" if policy=="video" else "geometry")[:,kind]
    if policy=="random" or not history:
        values=tie[rows]
    elif policy=="fixed":
        values=np.linalg.norm(arms.alternative[rows,kind,g.RULES.index("gate")],axis=-1)
    else:
        ix=np.concatenate([a for a,b in history])
        y=np.concatenate([b for a,b in history])
        y=(np.linalg.norm(y[:,1]-y[:,0],axis=-1)>g.LIMIT).astype(float)
        if len(ix)!=len(np.unique(ix)) or np.intersect1d(ix,rows).size:
            raise ValueError("Only learn from previous blocks")
        if policy=="permuted":
            y=y[np.random.default_rng([seed,613]).permutation(len(ix))]
        net=ExtraTreesRegressor(n_estimators=TREES,max_features=.55,min_samples_leaf=2,
                                n_jobs=1,random_state=seed)
        net.fit(x[ix],y)
        pred=np.stack([tree.predict(x[rows]) for tree in net.estimators_])
        mean,uncertain,transfer=score(pred)
        values={"likely":mean,"uncertain":uncertain}.get(policy,transfer)
    selected=[]
    for j,(ids,z) in enumerate(zip(groups,np.split(values,np.cumsum(list(map(len,groups)))[:-1]),strict=True)):
        if policy=="mixed" and j in random_slots[:BLOCK//2]:
            z=tie[ids]
        tied=np.flatnonzero(z>=z.max()-1.e-10)
        selected.append(ids[tied[np.argmax(tie[ids[tied]])]])
    return np.array(selected)


def collect(arms,task,scene,policy,seed,reader,kind=0):
    """Select the entire block before the reader reveals either outcome."""
    groups,tie,random_slots=order(task,scene,seed)
    history=[]
    plan=[]
    for i in range(0,len(groups),BLOCK):
        rule="random" if i<INITIAL else policy
        choice=choose(arms,rule,groups[i:i+BLOCK],tie,np.roll(random_slots,i//BLOCK),
                      history,seed+i,kind)
        ids,y=reader(choice,kind)
        if not np.isin(ids,choice).all() or len(ids)!=len(np.unique(ids)):
            raise ValueError("Unexpected observation")
        plan.append(np.column_stack((choice,np.isin(choice,ids))))
        history.append((ids,y))
    s=np.concatenate(plan)
    r=np.concatenate([a for a,b in history])
    y=np.concatenate([b for a,b in history])
    np.testing.assert_array_equal(r,s[s[:,1]==1,0])
    return s,r,y
