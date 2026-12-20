"""Correct the endpoint forecast for a new action from a single camera reading.

Train on the earlier H100 episodes, using one chosen variation and the
original movement at each training state. A held-out fold supplies first
attempt errors and the remaining errors of new movements. Estimate how
much of a first error to carry over. Do not expose task identifiers, true
object positions, terminal flags or the teacher action to the planner.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from scipy.spatial.distance import cdist

import reliability_contents as calibrated
from practice_effect import encode, measure, difference, solve
from practice_observations import gather,separate

FOLDS=4
SEED=22153
TREES=112
EPS=1.e-10
NAME=("prior","measured","global","learned","borrowed","opposite")


def reading(start,end):
    """Observe a displacement only when the object is visible in both frames."""
    if (start.shape!=end.shape or start.shape[1:]!=(3,8) or
        not np.isfinite(start).all() or not np.isfinite(end).all()):
        raise ValueError("Require three finite color summaries in each image")
    ok=(start[...,0]>0)&(end[...,0]>0)
    y=(end[...,1:3].astype(float)-start[...,1:3])*ok[...,None]
    return y,ok


def history(start,end,prior,hand):
    """Make reliability features from a measured outcome and a previous prediction."""
    y,ok=reading(start,end)
    if y.shape!=prior.shape or hand.shape!=(len(y),8) or not np.isfinite(prior).all():
        raise ValueError("Check the earlier forecast and arm reading")
    diff=(y-prior)*ok[...,None]
    size=np.linalg.norm(diff,axis=-1)
    before=start[...,3].astype(float)
    after=end[...,3].astype(float)
    ratio=np.log((1.+after)/(1.+before))
    f=np.stack((size,np.linalg.norm(y,axis=-1),np.linalg.norm(prior,axis=-1),
        np.sum(y*prior,axis=-1),ratio,abs(ratio),before,after,start[...,7],end[...,7],
        start[...,6],end[...,6],ok,np.broadcast_to(hand[:,7,None],ok.shape)),axis=-1)
    if not np.isfinite(f).all():
        raise ValueError("Invalid reliability features")
    return diff,ok,f


def transfer_gain(r,remaining,eligible,weights):
    """Project errors of the later movement onto errors of the first."""
    if (r.shape!=remaining.shape or r.shape[:-1]!=eligible.shape or eligible.dtype!=bool
            or weights.shape!=(len(r),) or not np.isfinite(r+remaining).all()
            or np.any(weights<=0.) or not np.isfinite(weights).all()):
        raise ValueError("Require paired finite errors and positive weights")
    den=np.sum(r*r,axis=-1)
    numerator=np.sum(r*remaining,axis=-1)
    include=eligible&(den>EPS)
    if not include.any():
        raise ValueError("Need at least one informative previous error")
    target=numerator[include]/den[include]
    w=(den*weights[:,None])[include]
    return include,target,w,float(np.average(target,weights=w).clip(0.,1.))


@dataclass
class Model:
    anchor: object
    global_gain: float
    adaptive: object
    reference: np.ndarray
    scales: np.ndarray
    discrepancy: np.ndarray

    def prior(self,geom,start):
        n=len(start)
        p=self.anchor.predict(geom.reshape(n*3,-1)).reshape(n,3,2)
        return p*(start[...,0:1]>0.)

    def predict(self,geom,start,end,hand):
        """Expose one observation. The test goal and second movement are absent."""
        n=len(start)
        p=self.prior(geom,start)
        diff,valid,f=history(start,end,p,hand)
        gain=self.adaptive.predict(f.reshape(n*3,-1)).reshape(n,3).clip(0.,1.)
        # Match a stored source error by observable pre-action geometry only.
        distance=cdist(geom.reshape(n*3,-1)/self.scales,self.reference)
        neighbor=distance.argmin(1).reshape(n,3)
        donor=self.discrepancy[neighbor]*valid[...,None]
        updated=gain[...,None]*diff
        positions=dict(prior=p,measured=p+diff,**{"global":p+self.global_gain*diff},
            learned=p+updated,borrowed=p+gain[...,None]*donor,opposite=p-updated)
        return positions,dict(valid=valid,observed=diff+p,gain=gain,nearest=neighbor,difference=diff)


def fit_anchor(geom,ok,labels,weights):
    z=geom.reshape(len(geom)*3,-1)
    sample=np.broadcast_to(weights[:,None],ok.shape)[ok]
    return calibrated.algorithm(z[ok.ravel()],labels[ok],sample)


def train(root):
    """Use four disjoint groups of layouts to estimate response to prior errors."""
    data=calibrated.part(calibrated.source(root),"train")
    cases,meta=gather(root)
    if meta["decisions"]!=1021 or set(data["split"])!={"train"}:
        raise ValueError("Require all 64 earlier practice episodes")
    for key in ("task","scene","call"):
        np.testing.assert_array_equal(cases[key],data[key])
    np.testing.assert_array_equal(cases["commands"][:,0],data["commands"][:,:15])
    inputs,outcomes,index=separate(cases)
    n=len(data["task"])
    w=calibrated.weights(data)
    start=inputs["now"][:,0,0].astype(float)
    end=outcomes["camera"][:,0,-1,0,0].astype(float)
    video=inputs["video"][:,:,0,0].astype(float)
    geom=calibrated.inputs(calibrated.permitted(data),start,video)["geometry"]
    y0,ok=reading(start,end)
    rng=np.random.default_rng(SEED)
    choose=rng.integers(1,9,size=n)
    rows=np.arange(n)
    first=np.zeros(n,int)
    y,visible=measure(inputs,outcomes,rows,first,choose,0)
    deltas=difference(encode(inputs,0,"video")["x"],rows,first,choose)
    prior=np.zeros_like(y0)
    effect=np.zeros_like(y0)
    layout=index["scene"]
    for group in range(FOLDS):
        test=layout%FOLDS==group
        if test.sum()==0 or set(layout[test])&set(layout[~test]):
            raise ValueError("Check cross-fitting split")
        model=fit_anchor(geom[~test],ok[~test],y0[~test],w[~test])
        anchor=model.predict(geom[test].reshape(test.sum()*3,-1)).reshape(test.sum(),3,2)
        prior[test]=anchor*(start[test,:,0:1]>0.)
        beta=solve(deltas[~test],y[~test],visible[~test])
        effect[test]=np.einsum("ncdp,p->ncd",deltas[test,-1],beta)
    target=outcomes["camera"][rows,choose,-1,0,0].astype(float)
    y1,v1=reading(start,target)
    diff,valid,f=history(start,end,prior,inputs["hand"])
    usable=valid&v1
    np.testing.assert_array_equal(usable,visible[:,-1])
    np.testing.assert_allclose((y1-y0)[usable],y[:,-1][usable],atol=1.e-9)
    take,labels,weight,alpha=transfer_gain(diff,y1-prior-effect,usable,w)
    learner=ExtraTreesRegressor(n_estimators=TREES,min_samples_leaf=16,max_features=.75,
        random_state=SEED,n_jobs=1).fit(f[take],labels,sample_weight=weight)
    base=fit_anchor(geom,ok,y0,w)
    scales=np.maximum(np.std(geom[valid],axis=0),1.e-5)
    info=dict(earlier=int(valid.sum()),matched=int(usable.sum()),used=int(take.sum()),
              alpha=alpha,positions=n,maximum_difference=float(np.linalg.norm(diff,axis=-1).max()))
    return Model(base,alpha,learner,geom[valid]/scales,scales,diff[valid]),info
