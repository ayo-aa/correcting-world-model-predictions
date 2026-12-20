"""Learn when a grip change matters by measuring both motions during practice.

Present the learner with the two candidate trajectories, the shared current
sensors and an optional summary of the original imagined video. The camera
returns the displacement of one tracked color for each executed action.
Simulator outcomes and object identity remain separate.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from continuation_learning import forest
from grasp_monitor import history
from motion_baseline import evidence,rule
from motion_learner import encode

LIMIT=5.
TREES=96
ACTIONS=np.array([[2,3],[4,5],[6,7],[8,9]])
TICK=np.array([0,2,5,8,11])
RULES=("still","gate","contact","fall")
N=510


def menu(m):
    if m==10:
        return ACTIONS.copy()
    if m==23:
        return np.column_stack([np.arange(7,13),np.arange(13,19)])
    if m==25:
        return np.column_stack([np.arange(13,19),np.arange(19,25)])
    raise ValueError("Unknown intervention menu")


@dataclass
class Pairs:
    core: np.ndarray
    video: np.ndarray
    orientation: np.ndarray
    alternative: np.ndarray
    points: np.ndarray

    def features(self,view="geometry"):
        if view=="geometry":
            return self.core
        if view=="video":
            return np.concatenate((self.core,self.video),axis=-1)
        raise ValueError("Select geometry or video")


def orientation(lo,hi):
    """Give each pair a reproducible direction even for nonmonotone commands."""
    if lo.shape!=hi.shape or lo.shape[-1]!=12 or not np.isfinite(lo+hi).all():
        raise ValueError("Check the two command sequences")
    order=np.sign(hi.mean(-1)-lo.mean(-1))
    delta=hi-lo
    idx=np.argmax(delta!=0.,axis=-1)
    first=np.take_along_axis(delta,idx[...,None],axis=-1)[...,0]
    return np.where(order==0.,np.sign(first),order)


def inputs(p,actions=None):
    p.check()
    x=p.paths
    g=x["finger"].clip(0.,1.)
    n,m,_=g.shape
    base=menu(m) if actions is None else actions
    if (base.ndim!=2 or base.shape[1]!=2 or not np.issubdtype(base.dtype,np.integer)
        or (base<0).any() or (base>=m).any()):
        raise ValueError("Select matched pairs")
    lo,hi=base.T
    u=x["request"][:,lo]
    np.testing.assert_array_equal(u,x["request"][:,hi])
    left=g[:,lo]
    right=g[:,hi]
    sign=orientation(left,right)
    low=np.where(sign[...,None]>=0.,left,right)
    high=np.where(sign[...,None]>=0.,right,left)
    z=evidence(x)
    state=np.column_stack((z["valid"],z["relative"],np.linalg.norm(z["relative"],axis=1),
                           z["xyz"][:,2],z["gap"],x["hand"][:,7],
                           history(p.prior_control,p.prior_reading)))
    d=np.linalg.norm(z["relative"][:,None,None]-u,axis=-1)
    common=np.broadcast_to(state[:,None],(n,len(lo),state.shape[1]))
    motion=encode(x)
    video=motion.inputs["video"][:,lo]
    arms=np.stack((motion.select("geometry")[:,lo],motion.select("geometry")[:,hi]),axis=2)
    hypotheses=rule(x)
    options=np.stack([hypotheses[k][:,hi]-hypotheses[k][:,lo] for k in RULES],axis=2)
    du=high-low
    gates=np.stack([(low<t)&(high>=t) for t in (.2,.5,.8)],axis=-1)
    features=(common,u[:,:,TICK],d[:,:,TICK],d.min(2),d.argmin(2),low,high,du,
              np.abs(du).mean(2),gates.sum(2),np.abs(du).max(2),
              options*sign[...,None,None],np.linalg.norm(options,axis=-1))
    x0=np.concatenate([t.reshape(n,len(lo),-1) for t in features],axis=-1)
    if not np.isfinite(x0).all():
        raise ValueError("Invalid pair descriptions")
    return Pairs(x0,video,sign,options,arms)


def assignments(total,seed,count=N):
    """Use one pair in each of 510 distinct states and retain the others for controls."""
    if not 0<count<=total//2:
        raise ValueError("Need sufficient source positions for distinct-state practice")
    rng=np.random.default_rng([seed,431])
    rows=rng.permutation(total)
    balanced=rng.permutation(np.arange(count)%len(ACTIONS))
    return rows[:count],rows[count:2*count],balanced


def read(z,rows,kind):
    """Only the two selected camera outcomes are accessible, with no retries."""
    if (rows.ndim!=1 or rows.shape!=kind.shape or not np.issubdtype(rows.dtype,np.integer)
        or len(np.unique(rows))!=len(rows) or (rows<0).any() or (rows>=len(z["ok"])).any()
        or not np.issubdtype(kind.dtype,np.integer) or (kind<0).any() or (kind>=len(ACTIONS)).any()):
        raise ValueError("Use one pair per selected state")
    arms=ACTIONS[kind]
    ok=z["ok"][rows[:,None],arms]
    if ok.dtype!=bool:
        raise ValueError("Expected binary camera status")
    use=ok.all(1)
    obs=z["motion"][rows[use,None],arms[use]].copy()
    if not np.isfinite(obs).all() or obs.shape!=(use.sum(),2,3):
        raise ValueError("Check the accepted stereo measurements")
    return rows[use],kind[use],obs


def response(obs,sign,models):
    """Derive the signed contrast, the movement event and the nearest physical rule."""
    if (obs.shape!=(len(sign),2,3) or models.shape!=(len(sign),len(RULES),3)
        or not np.isfinite(obs).all()):
        raise ValueError("Require exactly two observed positions and candidate effects")
    delta=obs[:,1]-obs[:,0]
    size=np.linalg.norm(delta,axis=1)
    event=(size>LIMIT).astype(float)
    losses=np.linalg.norm(models-delta[:,None],axis=2)
    # Use the zero-effect rule unless a different rule saves at least 2 mm.
    use=losses[:,0]-losses.min(1)>2.
    winner=np.where(use,losses.argmin(1),0)
    labels=np.eye(len(RULES))[winner]
    return event,delta*sign[:,None],labels


def predict(learner,x):
    n,m,d=x.shape
    y=learner.predict(x.reshape(n*m,d))
    return y.reshape(n,m,*y.shape[1:])


def fit(b,r,j,obs,weights,queries,seed,view="geometry",trees=TREES):
    """Keep the event, conditional mean and rule selector separate."""
    if len(obs)!=len(r) or r.shape!=j.shape or weights.shape!=r.shape or np.any(weights<=0.):
        raise ValueError("Match inputs to the accepted paired exposures")
    event,change,posterior=response(obs,b.orientation[r,j],b.alternative[r,j])
    x=b.features(view)[r,j]
    # Retain both outcome vectors as regression targets under exactly the same inputs.
    ordered=np.where((b.orientation[r,j]<0.)[:,None,None],obs[:,::-1],obs)
    targets=(event,change,posterior,ordered.reshape(len(obs),6))
    regressors=[forest(seed,trees).fit(x,t,sample_weight=weights) for t in targets]
    result={}
    for key,q in queries.items():
        f=q.features(view)
        prob,mean,belief,both=(predict(net,f) for net in regressors)
        joint=(both[:,:,3:]-both[:,:,:3])*q.orientation[...,None]
        identical=q.orientation==0.
        prob=np.where(identical,0.,prob).clip(0.,1.)
        direct=mean*q.orientation[...,None]
        mixed=np.einsum("bik,bikd->bid",belief,q.alternative)
        pairwise=np.linalg.norm(q.alternative[:,:,:,None]-q.alternative[:,:,None,:],axis=-1)
        expected=np.einsum("bik,bijk->bij",belief,pairwise)
        index=expected.argmin(-1)
        medoid=np.take_along_axis(q.alternative,index[...,None,None],axis=2)[:,:,0]
        result[key]=dict(probability=prob,direct=direct,mixture=mixed,medoid=medoid,joint=joint,
                         selective=np.where((prob>=.5)[...,None],mixed,0.))
    return result


def endpoints(b,r,j,obs,w,queries,seed,trees=TREES):
    """Fit the same two measured outcomes as individual action forecasts."""
    x=b.points[r,j]
    net=forest(seed,trees).fit(x.reshape(2*len(r),-1),obs.reshape(-1,3),
                               sample_weight=np.repeat(w,2))
    out={}
    for k,t in queries.items():
        n,c,_,d=t.points.shape
        y=net.predict(t.points.reshape(-1,d)).reshape(n,c,2,3)
        out[k]=y[:,:,1]-y[:,:,0]
    return out
