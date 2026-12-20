"""Prefix-conditioned mixture evidence and independent stored-candidate likelihoods.

All likelihoods condition on the initial observed joint angles as an exact
starting state. Each later angle has independent Gaussian measurement noise.
The returned log densities include all seven joints and every post-command
measurement. Commands and the initial state have no scored density here.
"""
from __future__ import annotations
import numpy as np
from scipy.special import logsumexp
from joint_mixture import PRIOR, B, G_LOW, G_HIGH, bias_integral

SCALE=1.5
CHUNK=64
CANDIDATE_CHUNK=256


def _measurements(command,observed,noise):
    q,y=np.asarray(command,dtype=float),np.asarray(observed,dtype=float)
    if (q.ndim!=3 or q.shape!=y.shape or q.shape[0]<1 or q.shape[2]!=7
            or not 2<=q.shape[1]<=13 or not np.isfinite(q).all() or not np.isfinite(y).all()):
        raise ValueError('Supply matching finite N x (k+1) x 7 arrays, with N positive and k from 1 through 12')
    if not np.isscalar(noise) or not np.isfinite(noise) or noise<=0.:
        raise ValueError('Supply a positive finite Gaussian standard deviation in radians')
    return q,y,float(noise)


def _operators(g,k):
    """Causal map from initial error and commanded increments to k position errors."""
    rho=np.exp(-1./(SCALE*(1.+g)))
    ticks=np.arange(1,k+1)
    decay=rho[:,None]**ticks
    lag=ticks[None,:]-ticks[:,None]
    kernel=np.where(lag>=0,rho[:,None,None]**np.maximum(lag,0),0.)
    kernel*=(-g*(1.-rho))[:,None,None]
    return np.concatenate((decay[:,None,:],kernel),axis=1),1.-decay


def infer(command,observed,*,noise=.001,nodes=161,return_log=False):
    """Return posterior mean theta; optionally return the new-arm log evidence.

    Inputs have shape N x (k+1) x 7. Theta has shape N x 2 x 7, with
    offsets in radians and fractional damping changes. A returned log-evidence
    array has shape N. The family prior is shared across the seven joints and
    follows the existing training mixture: 0.12, 0.22, 0.22 and 0.44.
    """
    q,y,noise=_measurements(command,observed,noise)
    if not isinstance(nodes,(int,np.integer)) or isinstance(nodes,bool) or nodes<16:
        raise ValueError('Use an integer quadrature order of at least 16')
    count,k=len(q),q.shape[1]-1
    point,weight=np.polynomial.legendre.leggauss(nodes)
    g=(G_LOW+G_HIGH)/2+(G_HIGH-G_LOW)/2*point
    log_weight=np.log(weight/2)
    operator,bias_weight=_operators(np.r_[0.,g],k)
    theta=np.empty((count,2,7)); evidence=np.empty(count)
    constant=-7*k*(np.log(noise)+.5*np.log(2*np.pi))
    for start in range(0,count,CHUNK):
        end=min(start+CHUNK,count);u,z=q[start:end],y[start:end]
        x=np.concatenate((z[:,:1]-u[:,:1],SCALE*np.diff(u,axis=1)),axis=1)
        x=x.transpose(0,2,1).reshape(-1,k+1)
        target=(z[:,1:]-u[:,1:]).transpose(0,2,1).reshape(-1,k)
        residual=target[:,None]-np.einsum('bi,gij->bgj',x,operator)
        log_zero=-np.sum((residual/noise)**2,axis=-1)/2
        log_bias,bmean=bias_integral(residual,bias_weight,noise)
        damping=log_zero[:,1:]+log_weight; both=log_bias[:,1:]+log_weight
        log_damping=logsumexp(damping,axis=1); log_both=logsumexp(both,axis=1)
        wd=np.exp(damping-log_damping[:,None]); wb=np.exp(both-log_both[:,None])
        joint=np.stack((log_zero[:,0],log_bias[:,0],log_damping,log_both),axis=-1)
        family=joint.reshape(end-start,7,4).sum(1)+np.log(PRIOR)
        normalizer=logsumexp(family,axis=1)
        posterior=np.exp(family-normalizer[:,None])
        zeros=np.zeros(len(x))
        bcomp=np.stack((zeros,bmean[:,0],zeros,np.sum(wb*bmean[:,1:],axis=1)),axis=-1)
        gcomp=np.stack((zeros,zeros,wd@g,wb@g),axis=-1)
        theta[start:end,0]=(bcomp.reshape(end-start,7,4)*posterior[:,None]).sum(-1)
        theta[start:end,1]=(gcomp.reshape(end-start,7,4)*posterior[:,None]).sum(-1)
        evidence[start:end]=normalizer+constant
    if not np.isfinite(theta).all() or not np.isfinite(evidence).all():
        raise FloatingPointError('The supplied scale exceeds finite mixture arithmetic')
    return (theta,evidence) if return_log else theta


def candidate_log_likelihood(command,observed,candidates,*,noise):
    """Score N x M x 2 x 7 stored point estimates and return N x M log densities.

    Noise is the supplied predictive standard deviation in radians. Each
    candidate predicts the entire prefix from the same initial observation.
    These likelihoods exclude candidate prior weights and parameter uncertainty.
    Candidate damping must exceed -1; GRU estimates may extend beyond the
    new-arm mixture's uniform supports. The function reads only this prefix.
    """
    q,y,noise=_measurements(command,observed,noise)
    p=np.asarray(candidates,dtype=float)
    if (p.ndim!=4 or p.shape[0]!=len(q) or p.shape[1]<1 or p.shape[2:]!=(2,7)
            or not np.isfinite(p).all() or np.any(p[:,:,1]<=-1.)):
        raise ValueError('Supply finite N x M x 2 x 7 candidates with positive physical damping')
    result=np.empty(p.shape[:2]);k=q.shape[1]-1
    constant=-7*k*(np.log(noise)+.5*np.log(2*np.pi))
    for i in range(0,len(q),CHUNK):
        u,z=q[i:i+CHUNK],y[i:i+CHUNK]
        for j in range(0,p.shape[1],CANDIDATE_CHUNK):
            theta=p[i:i+CHUNK,j:j+CANDIDATE_CHUNK]
            b,g=theta[:,:,0],theta[:,:,1]
            rho=np.exp(-1./(SCALE*(1.+g)))
            error=np.broadcast_to((z[:,0]-u[:,0])[:,None],b.shape).copy()
            squared=np.zeros(b.shape[:2])
            for t in range(1,k+1):
                change=(u[:,t]-u[:,t-1])[:,None]
                error=rho*error+(1.-rho)*(b-SCALE*g*change)
                residual=(u[:,t,None]+error-z[:,t,None])/noise
                squared+=np.sum(residual*residual,axis=-1)
            result[i:i+len(u),j:j+theta.shape[1]]=constant-squared/2
    if not np.isfinite(result).all():
        raise FloatingPointError('The supplied scale exceeds finite candidate arithmetic')
    return result
