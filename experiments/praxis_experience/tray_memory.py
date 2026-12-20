"""Active system identification using a memory of observed braking responses.

Training rows contain paired responses from independent restores. A decision
can see the first readout and the reply to its chosen next command. The model
has no access to simulator parameters. It can use the brake and speed ranges
and the precision of its sensors. The policy scores probes before goals arrive.
"""
from __future__ import annotations
from dataclasses import dataclass

import numpy as np

from tray_physics import (FIRST,PROBES,REFERENCE,EVALUATE,EVALUATE_SPEED,BRAKES,DELIVER,
                          EFFICIENCY,TOLERANCE,V0,SPEEDS,SPEED_RANGE,RESOLUTION)


def interpolate(curves,q):
    i=np.searchsorted(REFERENCE,q)
    assert np.all((i>0)&(i<len(REFERENCE)))
    w=(q-REFERENCE[i-1])/(REFERENCE[i]-REFERENCE[i-1])
    return curves[:,i-1]+w*(curves[:,i]-curves[:,i-1])


def grouped(codes):
    """Group integer sensor readings without information from future outcomes."""
    c=codes.reshape(len(codes),-1)
    if not (np.issubdtype(c.dtype,np.integer) and np.all((c>=0)&(c<256))):
        raise ValueError("Expected nonnegative sensor bins")
    key=np.zeros(len(codes),np.int64)
    for j in range(c.shape[1]):
        key=256*key+c[:,j]
    order=np.argsort(key,kind="stable")
    return np.split(order,1+np.flatnonzero(np.diff(key[order])))


@dataclass(frozen=True)
class Predictive:
    stop:np.ndarray
    slide:np.ndarray
    stable:np.ndarray
    dispersion:np.ndarray
    # The next fields represent response distributions for action selection.
    transport:np.ndarray
    delivery:np.ndarray
    n:int
    exact:int


def information(x,y):
    """Proportion of future squared-error risk removed by each measurement."""
    mean=y.mean(0)
    overall=np.mean((y-mean)**2)
    if overall<=1.e-16:return 0.,0.
    residual=0.
    for g in grouped(x):
        if len(g)==1:continue
        z=y[g]
        residual+=np.sum((z-z.mean(0))**2)/y.shape[1]
    reduction=overall-residual/len(x)
    return float(reduction),float(reduction/overall)


def velocity_power(outcomes):
    # Estimate the effect of entry speed using measured pairs from training.
    a=outcomes[:,:,0]
    b=outcomes[:,:,-1]
    ok=(a>1.e-3)&(b>1.e-3)
    return float(np.median(np.log(b[ok]/a[ok])/np.log(SPEEDS[-1]/SPEEDS[0])))


POLICIES=("predictive","motion_only","differences","uncertainty","entropy")


class Library:
    """A finite predictive distribution conditioned by measured bin matching."""

    def __init__(self,codes,stops,slides,minimum=8):
        self.codes=codes
        self.minimum=minimum
        self.power=velocity_power(slides)
        self.stop_power=velocity_power(stops)
        self.stop=stops[:,:,1]
        self.slide=slides[:,:,1]
        self.query=interpolate(self.slide,EVALUATE)*(EVALUATE_SPEED/V0)**self.power
        self.query_stop=interpolate(self.stop,EVALUATE)*(EVALUATE_SPEED/V0)**self.stop_power
        # Estimate the slip boundary halfway between adjacent measured commands.
        safe=self.slide<=1.e-7
        assert np.all(safe[:,0]) and not safe[:,-1].any()
        self.boundary=BRAKES[safe.sum(1)-1]
        self.query_safe=EVALUATE[None]<=self.boundary[:,None]
        self.difference=self.query-self.query.mean(1,keepdims=True)
        self.motion_scale=self.query.var(0).mean()
        self.stick_scale=self.query_safe.var(0).mean()
        self.move=interpolate(self.slide,DELIVER)
        self.ok=(BRAKES[None]<=self.boundary[:,None])&(BRAKES[None]>=EFFICIENCY*self.boundary[:,None])
        self.index={};self.cache={};self.acquired={}

    def index_for(self,probes):
        if probes not in self.index:
            z=self.codes[:,probes].reshape(len(self.codes),-1)
            groups=grouped(z)
            keys=np.stack([z[ids[0]] for ids in groups])
            by_key={tuple(k):v for k,v in zip(keys,groups)}
            self.index[probes]=(keys,groups,by_key)
        return self.index[probes]

    def posterior(self,probes,values):
        if not probes:return np.arange(len(self.codes)),len(self.codes)
        keys,groups,by_key=self.index_for(probes)
        rows=by_key.get(tuple(values),np.array([],int))
        exact=len(rows)
        if exact>=self.minimum:return rows,exact
        # Sparse or novel sensor combination. Expand in whole sensor bins,
        # preserving ties in the nearest occupied cell.
        d=np.sum((keys.astype(float)-values)**2,axis=-1)
        order=np.argsort(d)
        need=np.searchsorted(np.cumsum([len(groups[i]) for i in order]),self.minimum)
        ids=np.flatnonzero(d<=d[order[need]])
        return np.concatenate([groups[i] for i in ids]),exact

    def choose(self,first_reading):
        """Compute all choices from the first response and training data alone."""
        key=tuple(first_reading)
        if key not in self.acquired:
            rows,_=self.posterior((FIRST,),first_reading)
            motion=self.query[rows]
            stable=self.query_safe[rows].astype(float)
            diff=self.difference[rows]
            table=[]
            for p in range(len(PROBES)):
                z=self.codes[rows,p]
                m=information(z,motion)[0]/self.motion_scale
                a=information(z,stable)[0]/self.stick_scale
                r=information(z,diff)[0]
                mass=np.array([len(g)/len(rows) for g in grouped(z)])
                entropy=-np.sum(mass*np.log(mass))
                # The command is fixed during each probe, so raw outcome
                # uncertainty is the variance in the reported parcel motion.
                unc=np.var(z[:,1].astype(float)*RESOLUTION[1])
                table.append([.5*(m+a),m,r,unc,entropy])
            scores=np.array(table)
            self.acquired[key]=(np.argmax(scores,axis=0),scores)
        return self.acquired[key]

    def belief(self,probes,values):
        key=(probes,tuple(values))
        if key not in self.cache:
            ids,exact=self.posterior(probes,values)
            self.cache[key]=Predictive(self.query_stop[ids].mean(0),self.query[ids].mean(0),
                       self.query_safe[ids].mean(0),self.query[ids].std(0),
                       self.ok[ids].mean(0),np.sort(self.move[ids],axis=0),len(ids),exact)
        return self.cache[key]

    def hypotheses(self,first):
        picks=np.stack([self.choose(row)[0] for row in first])
        return dict(zip(POLICIES,picks.T))

    def responses(self,readings,a=None,b=None):
        """Read at most the two specified probes for each case."""
        if a is None and b is not None:raise ValueError("A second probe requires a first")
        if a is not None and not 0<=a<len(PROBES):raise IndexError(a)
        ids=np.arange(len(readings))
        if a is None:
            initial=self.belief((),())
            return [initial]*len(ids)
        first=readings[:,a]
        if b is None:
            return [self.belief((a,),row) for row in first]
        picks=np.broadcast_to(b,(len(ids),))
        if not np.all((picks>=0)&(picks<len(PROBES))):raise IndexError("Unknown probe")
        second=readings[ids,picks]
        return [self.belief((a,int(p)),v) if p!=a else self.belief((a,),v[:2])
                for p,v in zip(picks,np.column_stack((first,second)))]

    def plan(self,beliefs,targets):
        """Select commands from the inferred responses after targets arrive."""
        assert len(beliefs)==len(targets)
        a=np.empty(len(beliefs));b=np.empty_like(a);v=np.empty_like(b)
        keys={}
        for i,belief in enumerate(beliefs):
            keys.setdefault(id(belief),[]).append(i)
        for ix in keys.values():
            belief=beliefs[ix[0]]
            a[ix]=BRAKES[len(BRAKES)-1-np.argmax(belief.transport[::-1])]
            b[ix],v[ix]=deliver(belief.delivery,targets[ix],self.power)
        return a,b,v


def deliver(samples,targets,power):
    """Maximize predicted probability over entry speed and brake strength.

    Each sorted column holds the forecast displacements at one reference speed.
    The candidate speeds span the allowed range. A continuous candidate based on
    the posterior mean is also compared. Ties favor the smaller expected error.
    """
    scaling=(np.asarray(SPEED_RANGE)/V0)**power
    factors=np.geomspace(scaling[0],scaling[1],97)
    best_prob=np.full(len(targets),-np.inf)
    best_cmd=np.zeros(len(targets));best_v=np.zeros(len(targets))
    for command,d in zip(DELIVER,samples.T):
        average=d.mean()
        if average<=1.e-10:continue
        custom=(targets/average).clip(*scaling)
        q=np.column_stack((np.broadcast_to(factors,(len(targets),len(factors))),custom))
        a=np.searchsorted(d,(targets[:,None]-TOLERANCE)/q,side="left")
        b=np.searchsorted(d,(targets[:,None]+TOLERANCE)/q,side="right")
        successes=b-a
        mse=(q*average-targets[:,None])**2+q**2*d.var()
        score=successes-.5*mse/(1.+mse)
        best=score.argmax(1)
        idx=np.arange(len(targets)),best
        use=score[idx]>best_prob
        best_prob[use]=score[idx][use]
        best_cmd[use]=command
        best_v[use]=V0*q[idx][use]**(1./power)
    if np.any(best_cmd==0.):raise RuntimeError("No predicted sliding command")
    return best_cmd,best_v


def metrics(beliefs,truth):
    """Score held-out movements. This function has no role in acquisition."""
    stop,move=truth
    pred=np.stack([k.slide for k in beliefs])
    stable=np.stack([k.stable for k in beliefs])
    stop_hat=np.stack([k.stop for k in beliefs])
    err=pred-move
    absolute=np.abs(err)
    # Average pairwise effect error over all unordered query pairs. Computing
    # the mean absolute differences via sorted residuals avoids a quadratic array.
    q=err.shape[1]
    factors=2*np.arange(q)-q+1
    delta=(np.sort(err,axis=1)*factors).sum(1)*2./(q*(q-1))
    return dict(mae_mm=absolute.mean(1),mse_mm2=(err**2).mean(1),contrast_mae=delta,
             stable_brier=np.mean((stable-(move==0.))**2,axis=1),
             stop_mae_mm=np.abs(stop_hat-stop).mean(1),support=np.array([k.n for k in beliefs]),
             exact=np.array([k.exact for k in beliefs]))
