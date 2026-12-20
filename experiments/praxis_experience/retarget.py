"""Generate a new movement for a requested change from a recorded attempt.

The planner sees the original commands, initial sensors, one imagined video,
and a desired relative displacement in the fixed camera. The original pose
orientation and first control command stay fixed. No later command from the
teacher, future simulator state, or task name enters the optimization.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from practice_effect import encode

H=15
SCALE=.017
GRIP=.32
DELTA=.08
PENALTY=.25
ROUNDS=3
VIEW=("hand","video")
LEARNED=("hand-random","hand-transfer","video-routine","video-endpoints",
         "video-random","video-unrelated","video-handselected","hand-videoselected",
         "video-transfer")
METHODS=("repeat","hand","gate")+LEARNED+("reverse","camera","no-grip")
K=4


@dataclass
class Request:
    hand: np.ndarray
    now: np.ndarray
    video: np.ndarray
    command: np.ndarray
    goal: np.ndarray
    included: np.ndarray

    def check(self):
        n=len(self.goal)
        shapes=((n,8),(n,2,2,3,8),(n,3,2,2,3,8),(n,H,13),(n,3,2),(n,3))
        for a,size in zip(vars(self).values(),shapes,strict=True):
            if a.shape!=size or not np.isfinite(a).all():
                raise ValueError("One initial state, one proposed movement and one goal per row")
        if self.included.dtype!=bool or np.any(self.goal[~self.included]):
            raise ValueError("Goals must specify each included object")


def limit(z):
    if z.shape[-1]!=K or not np.isfinite(z).all():
        raise ValueError("Use three translations and a change to the gripper")
    x=z.copy()
    x[...,:3]/=np.maximum(1.,np.linalg.norm(x[...,:3],axis=-1,keepdims=True))
    x[...,3]=np.clip(x[...,3],-1.,1.)
    return x


def commands(base,z):
    """Smooth a bounded endpoint correction over the first six intervals."""
    if base.shape!=(len(z),H,13) or z.ndim!=3 or not np.isfinite(base).all():
        raise ValueError("Invalid basis")
    if np.max(abs(limit(z)-z))>1.e-10:
        raise ValueError("Command exceeds permitted change")
    ramp=np.clip(np.arange(H)/6.,0.,1.)
    f=10.*ramp**3-15.*ramp**4+6.*ramp**5
    p=np.repeat(base[:,None].astype(float),z.shape[1],axis=1)
    p[...,:3]+=SCALE*f[None,None,:,None]*z[:,:,None,:3]
    g=p[...,12]
    aim=g.clip(0.,1.)+GRIP*f[None,None,:]*z[:,:,3:4]
    p[...,12]=np.where((z[:,:,3:4]!=0.)&(f>0.),aim.clip(0.,1.),g)
    return p.astype(base.dtype)


def predict(x,params,method,weights,profile):
    """Predict changes from the anchor, holding the proposed video constant."""
    z=np.concatenate([np.zeros((len(params),1,K)),params],axis=1)
    inputs=dict(commands=commands(x.command,z),now=x.now,video=x.video,hand=x.hand)
    features=encode(inputs,profile,method.split("-")[0] if method in LEARNED else "hand")
    if method in ("gate","hand"):
        value=features[method][:,:,-1]
    elif method in LEARNED:
        value=np.einsum("nmcdp,p->nmcd",features["x"][:,:,-1],weights[method])
    else:
        raise ValueError("Unknown forward model")
    return (value[:,1:]-value[:,:1])*x.included[:,None,:,None]


def cost(goal,pred,z):
    return np.sum((pred-goal[:,None])**2,axis=(2,3))+PENALTY*np.sum(z*z,axis=2)


def optimize(x,method,weights,profile=0,close=True):
    """Use bounded finite differences with a damped step and a line search."""
    x.check()
    n=len(x.goal)
    z=np.zeros((n,K))
    probes=DELTA*np.eye(K)
    if not close:
        probes[-1]=0.
    for _ in range(ROUNDS):
        sample=limit(z[:,None]+np.vstack([np.zeros(K),probes,-probes]))
        y=predict(x,sample,method,weights,profile)
        d=((y[:,1:K+1]-y[:,K+1:])/(2*DELTA)).reshape(n,K,-1)
        target=(x.goal-y[:,0]).reshape(n,-1)
        A=np.einsum("nki,nji->nkj",d,d)+PENALTY*np.eye(K)
        b=np.einsum("nki,ni->nk",d,target)-PENALTY*z
        step=np.linalg.solve(A,b[...,None])[...,0]
        proposals=limit(z[:,None]+np.array([0.,1.,.5,.25,1.5])[None,:,None]*step[:,None])
        forecasts=predict(x,proposals,method,weights,profile)
        j=cost(x.goal,forecasts,proposals).argmin(1)
        z=proposals[np.arange(n),j]
        best=forecasts[np.arange(n),j]
    if np.any(cost(x.goal,best[:,None],z[:,None])[:,0]>np.sum(x.goal**2,axis=(1,2))+1.e-8):
        raise ValueError("Failed to preserve the original solution")
    return z,best
