"""Use a robot's own closing commands and finger readings as weak supervision.

The learner receives one measurement per training decision. It infers
whether closing met resistance. Pad contacts are unavailable to learning.
The evaluator asks whether both pads actually touch the specified object,
whether changing an action changes contact, and which action maintains it.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

import motion_learner as motion
from motion_baseline import evidence, validate

TOLERANCE = .10
THRESHOLDS = (.05, TOLERANCE, .15, .20)
VIEWS = ("command","geometry","past","video")
MEANS = ("free","fixed","closed","average","contact")
TREES = 96


def gap(control,reading):
    """A positive difference means that the fingers closed less than requested."""
    if (control.shape!=reading.shape or not np.isfinite(control).all()
            or not np.isfinite(reading).all() or (reading<0.).any() or (reading>1.).any()):
        raise ValueError("Match finite commands to closure readings in [0,1]")
    return np.clip(control,0.,1.)-reading


def opposed(control,reading,limit=TOLERANCE):
    if not 0.<limit<1.:
        raise ValueError("Invalid gap threshold")
    return gap(control,reading)>limit


def current(controls,reading):
    if controls.shape!=(len(reading),9) or reading.shape!=(len(reading),10):
        raise ValueError("Use only the nine available control steps")
    prior=controls[:,-1]
    actual=reading[:,-1]
    return {**{f"gap-{t:g}":opposed(prior,actual,t) for t in THRESHOLDS},
            "command":prior>=.5,"reading":(actual>.1)&(actual<.9),
            "stable":np.all(opposed(controls[:,-2:],reading[:,-2:]),axis=1)}


def history(controls,reading):
    current(controls,reading)
    residual=gap(controls,reading[:,1:])
    return np.column_stack([controls[:,-3:],reading[:,-4:-1],residual[:,-3:],
                            residual.mean(1),residual.std(1),np.max(residual,axis=1),
                            np.diff(reading[:,-4:],axis=1),np.diff(controls[:,-4:],axis=1),
                            (residual>TOLERANCE).mean(1)])


@dataclass
class Proposal:
    """Strict boundary between proposed actions and measured consequences."""
    paths: dict
    prior_control: np.ndarray
    prior_reading: np.ndarray

    def check(self):
        validate(self.paths)
        current(self.prior_control,self.prior_reading)
        np.testing.assert_array_equal(self.paths["hand"][:,7],self.prior_reading[:,-1])


def encode(proposal):
    proposal.check()
    x=proposal.paths
    command=x["finger"].astype(float)
    n,m,_=command.shape
    def broadcast(z):
        return np.broadcast_to(z[:,None],(n,m,z.shape[1]))
    base=motion.encode(x)
    g=base.select("geometry")
    c=base.inputs["hand"]
    h=broadcast(history(proposal.prior_control,proposal.prior_reading))
    ends=np.stack([command[:,:,j:].mean(-1) for j in (-1,-2,-3)],axis=2)
    closed=proposal.prior_reading[:,-1,None,None]
    response=np.concatenate([h,ends,ends-closed],axis=2)
    values={"command":np.concatenate([c,ends],axis=2),
            "geometry":np.concatenate([g,ends],axis=2),
            "past":np.concatenate([g,response],axis=2),
            "video":np.concatenate([g,response,base.inputs["video"]],axis=2)}
    if any(a.ndim!=3 or a.shape[:2]!=(n,m) or not np.isfinite(a).all() for a in values.values()):
        raise ValueError("Invalid command encoding")
    return values


def comparator(proposal):
    """Predict contact using fixed hand and camera rules only."""
    proposal.check()
    x=proposal.paths
    z=evidence(x)
    n,m,_=x["finger"].shape
    u,g=x["request"],x["finger"]
    delta=z["relative"][:,None]
    close=x["hand"][:,7]
    near=z["valid"]&(np.linalg.norm(z["relative"],axis=1)<=35.)
    held=np.broadcast_to((near&(close>.1)&(close<.9))[:,None],(n,m)).copy()
    obj=np.zeros((n,m,3))
    tip=np.zeros_like(obj)
    for j in range(12):
        nearby=np.linalg.norm(tip-(delta+obj),axis=-1)<=35.
        held=(held&(g[...,j]>=.2))|(nearby&(g[...,j]>=.5))
        obj+=held[...,None]*(u[:,:,j]-tip)
        tip=u[:,:,j]
    simple=g[...,-1]>=.5
    initial=opposed(proposal.prior_control[:,-1],close)
    return dict(free=np.zeros((n,m)),fixed=np.broadcast_to(initial[:,None],(n,m)).astype(float),
                closed=simple.astype(float),average=g.clip(0.,1.).mean(-1),contact=np.where(z["valid"][:,None],held,simple).astype(float))


def selected(paths,sensor,choices,threshold=TOLERANCE):
    """Read exactly the chosen final closure. Leave the other measurements hidden."""
    n,m,_=paths["finger"].shape
    if (sensor.shape!=(n,m,8) or choices.shape!=(n,) or
        not np.issubdtype(choices.dtype,np.integer) or (choices<0).any() or (choices>=m).any()):
        raise ValueError("Use one valid observation for each training position")
    r=np.arange(n)
    return opposed(paths["finger"][r,choices,-1],sensor[r,choices,-1],threshold).astype(float)


def estimate(x,target,weight,seed,tests,trees=TREES):
    if x.ndim!=2 or len(x)!=len(target) or np.any(weight<=0.) or weight.shape!=target.shape:
        raise ValueError("Align training features, endpoint estimates and weights")
    net=ExtraTreesRegressor(n_estimators=trees,max_features=.55,min_samples_leaf=3,
                            random_state=seed,n_jobs=1)
    net.fit(x,target,sample_weight=weight)
    result={}
    for k,f in tests.items():
        v=net.predict(f.reshape(-1,x.shape[1])).reshape(f.shape[:2])
        if np.any(v< -1.e-8) or np.any(v>1.+1.e-8):
            raise ValueError("Invalid action score")
        result[k]=v.clip(0.,1.)
    return result


def sample(base,clock):
    """Return the two contact scores for a matched action pair."""
    if base.ndim!=2:
        raise ValueError("Expected state and choice dimensions")
    if clock=="grip":
        if base.shape[1]==23:
            return base[:,7:13],base[:,13:19]
        if base.shape[1]==25:
            return base[:,13:19],base[:,19:25]
    if clock=="arm":
        if base.shape[1]==23:
            return base[:,1:19:2],base[:,2:19:2]
        if base.shape[1]==25:
            return base[:,1:25:2],base[:,2:25:2]
    raise ValueError("Unrecognized paired design")


def metrics(pred,truth):
    """Use the simulator contact signal only when scoring predictions."""
    if (pred.shape!=truth.shape or truth.dtype!=bool or not np.isfinite(pred).all()
            or np.any(pred<0.) or np.any(pred>1.)):
        raise ValueError("Require probabilities and independent contact outcomes")
    actual=truth.astype(float)
    err=(pred-actual)**2
    y=actual[:,1:]
    outputs=dict(brier=err[:,1:].mean(1),native=err[:,0],
                 positive=y.mean(1),assigned=pred[:,1:].mean(1),
                 accurate=((pred[:,1:]>=.5)==y).mean(1),
                 false_pos=((pred[:,1:]>=.5)&(y==0.)).mean(1),
                 false_neg=((pred[:,1:]<.5)&(y==1.)).mean(1))
    for label in ("arm","grip"):
        a,b=sample(pred,label)
        u,v=sample(actual,label)
        change=v-u
        predicted=b-a
        active=np.abs(change)
        direction=np.sign(predicted)
        benefit=.5*change*direction
        additional=dict(squared=(predicted-change)**2,active=active,estimate=np.abs(predicted),
                        progress=benefit,correct=.5*active+benefit,
                        wrong=.5*active-benefit,opportunity=.5*active,
                        confident=np.abs(predicted)>.5,hit=(np.abs(predicted)>.5)&(active>0.),
                        false=(np.abs(predicted)>.5)&(active==0.))
        outputs.update({label+"_"+k:v.mean(1) for k,v in additional.items()})
    return outputs
