"""Randomize selection so that practice can represent all source situations.

Each group contains the eligible starts of one source episode. Compare
expected predictive information gain on other groups to uncertainty about
the chosen case. The learner observes one pair per group. Record the
probability of selecting each observed pair before revealing the outcome.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.special import xlogy
from sklearn.ensemble import ExtraTreesRegressor

from choose_practice import INITIAL, BLOCK, TREES, order, score
import grip_pairs as grip

ROUTES=("random","fixed","likely","bald","transfer","epig","cross","video","permuted")
FRACTION=.5
TOL=1.e-10


def entropy(p):
    """Binary entropy in nats, including constant predictors."""
    q=np.clip(p,0.,1.)
    return -xlogy(q,q)-xlogy(1.-q,1.-q)


def utility(draws,episode,task):
    """Estimate predictive information with a finite mixture of trees.

    Draw one tree for two observations. Given the tree, assume independent
    Bernoulli outcomes. Give each other episode equal weight regardless of
    how many starting positions it provides. Cross-task scores exclude all
    episodes of the task under consideration.
    """
    if (draws.ndim!=2 or draws.shape[0]<2 or not np.isfinite(draws).all() or
            np.any((draws<0.)|(draws>1.)) or episode.shape!=draws.shape[1:] or
            task.shape!=episode.shape or len(np.unique(task))<2):
        raise ValueError("Use bounded predictions from multiple trees and tasks")
    mu=draws.mean(0)
    bald=entropy(mu)-entropy(draws).mean(0)
    joint=np.einsum("ij,ik->jk",draws,draws)/len(draws)
    x=mu[:,None]
    z=mu[None,:]
    # Sum over four possible pairs of outcomes. Evaluate 0 log 0 as zero.
    dependence=entropy(x)+entropy(z)
    for a in (joint,x-joint,z-joint,1.-x-z+joint):
        t=np.maximum(a,0.)
        dependence+=xlogy(t,t)
    if np.min(dependence)<-1.e-9:
        raise ValueError("Inconsistent joint predictions")
    u,idx,count=np.unique(episode,return_inverse=True,return_counts=True)
    if any(len(np.unique(task[episode==e]))!=1 for e in u):
        raise ValueError("Give every task and scene a distinct episode ID")
    def avg(mask):
        w=mask/count[idx][None,:]
        return np.maximum(0.,(w*dependence).sum(1)/w.sum(1))
    return np.maximum(bald,0.),avg(episode[:,None]!=episode),avg(task[:,None]!=task)


def propensity(values,share=FRACTION):
    """Mix a uniform draw with a uniform draw among the top-scoring states."""
    if (values.ndim!=1 or len(values)==0 or not np.isfinite(values).all() or
            not 0.<=share<1.):
        raise ValueError("Each candidate needs a positive sampling probability")
    winners=values>=values.max()-TOL
    return (1.-share)/len(values)+share*winners/winners.sum(),winners


@dataclass
class Observed:
    rows: np.ndarray
    population: np.ndarray
    probability: np.ndarray
    greedy: np.ndarray
    selected: np.ndarray
    average: np.ndarray
    valid: np.ndarray
    event: np.ndarray

    def ratio(self):
        """Give a sampled position its probability under uniform practice."""
        return 1./(self.population*self.probability)

    def frequency(self):
        """Estimate event frequency under uniform selection among valid tracks.

        Estimate numerator and denominator separately. The historical model
        provides a forecast for each available position before selection.
        Missing outcomes contribute zero to both totals. The finite-sample
        ratio and clipping can introduce bias.
        """
        w=self.ratio()
        observed=self.event.astype(float)
        full=self.average+w*(observed-self.selected)
        usable=1.+w*(self.valid.astype(float)-1.)
        if (not np.isfinite(full+usable).all() or np.any(self.event&~self.valid)
            or np.any(w<=0.) or usable.sum()<=0.):
            raise ValueError("Invalid sampling history")
        return float(np.clip(full.sum()/usable.sum(),0.,1.))


def shifted(p,w,target):
    """Find a common additive adjustment matching a frequency in practice."""
    if (p.ndim!=1 or p.shape!=w.shape or np.any(w<=0) or not np.isclose(w.sum(),1.)
            or not 0<=target<=1. or not np.isfinite(p).all() or np.any((p<0)|(p>1))):
        raise ValueError("Use finite probabilities with normalized weights")
    lo,hi=-1.,1.
    for _ in range(48):
        mid=(lo+hi)/2
        if np.dot(w,np.clip(p+mid,0.,1.))<target:
            lo=mid
        else:
            hi=mid
    return (lo+hi)/2


def draws(x,y,q,seed):
    model=ExtraTreesRegressor(n_estimators=TREES,max_features=.55,
        min_samples_leaf=2,n_jobs=1,random_state=seed)
    model.fit(x,y.astype(float))
    return np.stack([tree.predict(q) for tree in model.estimators_]).clip(0.,1.)


def acquire(table,task,scene,seed,kind,rule,reader):
    if rule not in ROUTES or kind not in (0,2):
        raise ValueError("Unexpected sampling strategy")
    groups,tie,_=order(task,scene,seed)
    choose_top=np.random.default_rng([seed,18173]).random(len(groups))<FRACTION
    base=table.core[:,kind]
    enriched=table.features("video")[:,kind] if rule=="video" else base
    logs=[]
    for start in range(0,len(groups),BLOCK):
        block=groups[start:start+BLOCK]
        rows=np.concatenate(block)
        sizes=np.array([len(z) for z in block])
        if start<INITIAL:
            previous=np.full(len(rows),.5)
            values=np.zeros(len(rows))
        else:
            ix=np.concatenate([v.rows[v.valid] for v in logs])
            y=np.concatenate([v.event[v.valid] for v in logs])
            if np.intersect1d(ix,rows).size or not len(y):
                raise ValueError("Use only earlier observations")
            predictions=draws(base[ix],y,base[rows],seed+start)
            previous=predictions.mean(0)
            if rule=="permuted":
                shuffled=np.random.default_rng([seed+start,613]).permutation(y)
                predictions=draws(base[ix],shuffled,base[rows],seed+start)
            if rule=="video":
                predictions=draws(enriched[ix],y,enriched[rows],seed+start)
            bald,other,cross=utility(predictions,np.repeat(np.arange(BLOCK),sizes),task[rows])
            fixed=np.linalg.norm(table.alternative[rows,kind,grip.RULES.index("gate")],axis=-1)
            values=dict(random=np.zeros(len(rows)),fixed=fixed,likely=previous,bald=bald,
                        transfer=score(predictions)[2],epig=other,cross=cross,video=cross,
                        permuted=cross)[rule]
        choices=[]
        for j,part in enumerate(np.split(np.arange(len(rows)),np.cumsum(sizes)[:-1])):
            z=values[part]
            prob,top=propensity(z)
            greedy=choose_top[start+j] and start>=INITIAL and rule!="random"
            loc=np.argmax(np.where(top if greedy else np.ones(len(part),bool),tie[rows[part]],-1.))
            choices.append((part[loc],prob[loc],greedy,previous[part].mean()))
        selected,probability,greedy,average=map(np.asarray,zip(*choices,strict=True))
        chosen=rows[selected]
        ids,y=reader(chosen,kind)
        valid=np.isin(chosen,ids)
        np.testing.assert_array_equal(ids,chosen[valid])
        event=np.zeros(len(chosen),bool)
        event[valid]=np.linalg.norm(y[:,1]-y[:,0],axis=-1)>grip.LIMIT
        logs.append(Observed(chosen,sizes,probability,greedy,previous[selected],average,valid,event))
    result=Observed(**{k:np.concatenate([getattr(v,k) for v in logs]) for k in vars(logs[0])})
    if len(result.rows)!=64 or len(np.unique(result.rows))!=64:
        raise ValueError("Expected one pair per source episode")
    return result
