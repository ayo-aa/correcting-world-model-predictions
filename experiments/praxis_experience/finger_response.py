"""Estimate finger resistance and predict its timing on an unfamiliar movement.

The two fitted coefficients estimate the fraction of the outstanding movement
that a freely moving gripper can complete and the effect of recent velocity.
Use a single selected trace per practice state. The simulator's contact bits
are deliberately absent. Supply the planned path, the current sensors and the
previous nine commands to predict a new trajectory.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from grasp_monitor import Proposal, gap, opposed
from motion_baseline import evidence

H=12
RATE=.20
MIN_REQUEST=.05
TOL=.03
FLOOR=.04
TREES=64


@dataclass(frozen=True)
class Servo:
    response: float
    carry: float
    support: int


def motion(prior,request,reading):
    """Finite differences relative to each preceding measured finger position."""
    if (prior.shape!=(len(reading),10) or reading.ndim!=2 or request.shape!=reading.shape
            or reading.shape[1]!=H or not np.isfinite(prior).all()
            or np.any(prior<0.) or np.any(prior>1.)):
        raise ValueError("Align ten earlier states and twelve later sensor readings")
    residual=gap(request,reading)
    past=np.column_stack([prior[:,-2:],reading])
    speed=np.diff(past,axis=-1)
    aim=request.clip(0.,1.)-past[:,1:-1]
    return aim,speed[:,:-1],speed[:,1:],residual


def fit(prior,request,reading):
    """Fit a one-step response from changes with observable closing motion."""
    aim,speed,moved,_=motion(prior,request,reading)
    use=(aim>MIN_REQUEST)&(moved>RATE*aim)
    design=np.column_stack([aim[use],speed[use]])
    if len(design)<16 or np.linalg.matrix_rank(design)<2:
        raise ValueError("Need varied closing trajectories to estimate free motion")
    params=np.linalg.lstsq(design,moved[use],rcond=None)[0]
    if not np.isfinite(params).all() or not (0.<params[0]<1. and -1.<params[1]<1.):
        raise ValueError("Unstable finger dynamics")
    return Servo(float(params[0]),float(params[1]),int(use.sum()))


def detect(prior,request,reading,servo):
    aim,previous,moved,residual=motion(prior,request,reading)
    expected=servo.response*aim+servo.carry*previous
    return (expected-moved>TOL)&(residual>FLOOR)


def reveal(p,record,choice):
    """Use the historical reading for precisely one executed movement."""
    p.check()
    reading=record.selected(choice)
    u=p.paths["finger"][np.arange(len(choice)),choice]
    prior=p.prior_reading
    model=fit(prior,u,reading)
    return model,{"gap":opposed(u,reading),"model":detect(prior,u,reading,model)}


def encode(p:Proposal):
    """Construct forecast inputs using commands up to each possible horizon."""
    p.check()
    x=p.paths
    request=x["request"].astype(float)
    u=x["finger"].clip(0.,1.).astype(float)
    n,c,h=u.shape
    z=evidence(x)
    current=p.prior_reading[:,-1]
    last=p.prior_control[:,-1].clip(0.,1.)
    prior=np.column_stack([current,last,last-current,current-p.prior_reading[:,-2],
               z["valid"],z["relative"],np.linalg.norm(z["relative"],axis=-1),
               z["xyz"][:,2],z["hand"][:,2],z["gap"]])
    obs=np.broadcast_to(prior[:,None,None,:],(n,c,H,prior.shape[1]))
    dist=np.linalg.norm(request-z["relative"][:,None,None],axis=-1)
    d=np.diff(request,axis=2,prepend=np.zeros_like(request[:,:,:1]))
    first=np.broadcast_to(last[:,None,None],(n,c,1))
    prev=np.concatenate((first,u[:,:,:-1]),axis=2)
    step=np.arange(1,H+1,dtype=float)
    seq=np.stack([np.broadcast_to(step,u.shape),u,prev,u-prev,u-current[:,None,None],
                  np.minimum.accumulate(u,axis=2),np.maximum.accumulate(u,axis=2),
                  np.cumsum(u,axis=2)/step,dist,np.minimum.accumulate(dist,axis=2),
                  np.linalg.norm(request,axis=-1),np.linalg.norm(d,axis=-1)],axis=3)
    matrix=np.concatenate((obs,seq,request,d),axis=3)
    if not np.isfinite(matrix).all():
        raise ValueError("Missing current observations or future commands")
    return matrix.astype(np.float32)


def learn(x,target,weights,seed,trees=TREES):
    if (x.ndim!=3 or target.shape!=x.shape[:2] or x.shape[1]!=H or target.dtype!=bool
        or weights.shape!=(len(x),) or (weights<=0.).any() or not np.isfinite(weights).all()):
        raise ValueError("One supervised trajectory and weight per starting position")
    model=ExtraTreesRegressor(n_estimators=trees,max_features=.55,min_samples_leaf=5,
                              n_jobs=1,random_state=seed)
    model.fit(x.reshape(-1,x.shape[-1]),target.ravel().astype(float),
              sample_weight=np.repeat(weights,H))
    return model


def predict(model,features):
    if features.ndim!=4 or features.shape[2]!=H:
        raise ValueError("Use all planned control steps")
    values=model.predict(features.reshape(-1,features.shape[-1])).reshape(features.shape[:-1])
    if not np.isfinite(values).all() or (values< -1.e-7).any() or (values>1.+1.e-7).any():
        raise ValueError("Invalid contact probability")
    return values.clip(0.,1.)


def initial(p):
    n,m,_=p.paths["finger"].shape
    held=opposed(p.prior_control[:,-1],p.prior_reading[:,-1])
    return np.broadcast_to(held[:,None,None],(n,m,1)).astype(float)


def integrate(p,trace,start=None):
    """Approximate the change in object position during each control interval.

    Fractional contact weights interpolate motion between two hypotheses.
    One follows the commanded hand, and the other stays stationary. A separate
    check uses this function with evaluator-only contact labels.
    """
    u=p.paths["request"]
    if (trace.shape!=u.shape[:-1] or not np.isfinite(trace).all() or (trace<0.).any()
            or (trace>1.).any()):
        raise ValueError("Supply bounded contact scores for every proposed control")
    if start is None:
        start=initial(p)
    if start.shape!=trace[:,:,:1].shape or not np.isfinite(start).all():
        raise ValueError("Mismatched initial grasp")
    prob=np.concatenate((start,trace),axis=2).astype(float)
    fraction=.5*(prob[:,:,1:]+prob[:,:,:-1])
    step=np.diff(u,axis=2,prepend=np.zeros_like(u[:,:,:1]))
    return np.sum(fraction[...,None]*step,axis=2)
