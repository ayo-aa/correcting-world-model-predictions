"""Refit the physical posterior from an observed trajectory with known controller edits.

The original command u stays in the inverse kinematics frame. During tick t the
controller shifts both ramp endpoints by edits[t]. Its motor feedforward still
uses u[t+1]-u[t]. The edit enters the tracking error exactly once on that tick,
then decays with the candidate's time constant. The posterior uses one shared
mechanism family for all seven joints and no stored parameter estimates.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.special import logsumexp

import joint_prefix as prefix

VERSION = "joint-update-v1"
NOISE = .002
NODES = 321
LENGTHS = (2,12)


@lru_cache(maxsize=8)
def _quadrature(nodes):
    x,w = np.polynomial.legendre.leggauss(nodes)
    lo,hi = prefix.G_LOW,prefix.G_HIGH
    return (lo+hi)/2+(hi-lo)/2*x,np.log(w/2)


@lru_cache(maxsize=16)
def _operators(k,nodes):
    g, log_weights = _quadrature(nodes)
    damping = np.r_[0.,g]
    command, bias = prefix._operators(damping,k)
    # Each edit contributes (1-rho)*rho**(target_tick-edit_tick) to every
    # current or later observation, including candidates with g exactly zero.
    rho = np.exp(-1./(prefix.SCALE*(1.+damping)))[:,None,None]
    ticks = np.arange(k)
    lag = ticks[None,:]-ticks[:,None]
    edit = np.where(lag>=0,(1.-rho)*rho**np.maximum(lag,0),0.)
    return g, log_weights, command, bias, edit


def _array(value, label):
    a = np.asarray(value)
    if a.dtype.kind not in "fiu" or not np.isfinite(a).all():
        raise ValueError(f"Supply finite real {label}.")
    return a.astype(np.float64,copy=False)


def infer(u,y,edits,*,noise=NOISE,nodes=NODES):
    """Return [N,2,7] posterior means for bias in radians and fractional damping.

    Supply original desired joint positions and measured positions [N,k+1,7]
    with k in {2,12}. Row zero is the exact initial state. Supply the actual
    additive shifts [N,k,7] applied over those k completed ticks, in radians.
    Each later measurement has independent Gaussian noise. Each original
    family uses the bounds and prior probabilities from joint_prefix.
    """
    q = _array(u,"commands")
    measured = _array(y,"measurements")
    c = _array(edits,"edits")
    if (q.ndim != 3 or not len(q) or q.shape[-1] != 7 or q.shape[1]-1 not in LENGTHS
            or q.shape != measured.shape or c.shape != q[:,1:].shape):
        raise ValueError("Expected [N,k+1,7] samples and [N,k,7] edits for two or twelve transitions.")
    if (not np.isscalar(noise) or np.asarray(noise).dtype.kind not in "fiu"
            or not np.isfinite(noise) or noise <= 0.):
        raise ValueError("Expected a positive finite noise scale.")
    if not isinstance(nodes,(int,np.integer)) or nodes < 16:
        raise ValueError("Use an integer quadrature order of at least 16.")
    noise = float(noise)
    k = q.shape[1]-1
    g, log_weight, command, bias, intervention = _operators(k,int(nodes))
    theta = np.empty((len(q),2,7))
    # Keep the same summation order as the unedited estimator for exact parity.
    for start in range(0,len(q),prefix.CHUNK):
        stop = min(len(q),start+prefix.CHUNK)
        v,z = q[start:stop],measured[start:stop]
        x = np.concatenate((z[:,:1]-v[:,:1],prefix.SCALE*np.diff(v,axis=1)),axis=1)
        x = x.transpose(0,2,1).reshape(-1,k+1)
        target = (z[:,1:]-v[:,1:]).transpose(0,2,1).reshape(-1,k)
        residual = target[:,None]-np.einsum("bi,gij->bgj",x,command)
        if np.any(c[start:stop]):
            edited = c[start:stop].transpose(0,2,1).reshape(-1,k)
            residual -= np.einsum("bi,gij->bgj",edited,intervention)
        log_zero = -np.sum((residual/noise)**2,axis=-1)/2
        log_bias, bmean = prefix.bias_integral(residual,bias,noise)
        damping = log_zero[:,1:]+log_weight
        both = log_bias[:,1:]+log_weight
        log_damping = logsumexp(damping,axis=1)
        log_both = logsumexp(both,axis=1)
        wd = np.exp(damping-log_damping[:,None])
        wb = np.exp(both-log_both[:,None])
        joint = np.stack((log_zero[:,0],log_bias[:,0],log_damping,log_both),axis=-1)
        family = joint.reshape(stop-start,7,4).sum(1)+np.log(prefix.PRIOR)
        posterior = np.exp(family-logsumexp(family,axis=1)[:,None])
        zeros = np.zeros(len(x))
        bcomp = np.stack((zeros,bmean[:,0],zeros,np.sum(wb*bmean[:,1:],axis=1)),axis=-1)
        gcomp = np.stack((zeros,zeros,wd@g,wb@g),axis=-1)
        theta[start:stop,0] = (bcomp.reshape(stop-start,7,4)*posterior[:,None]).sum(-1)
        theta[start:stop,1] = (gcomp.reshape(stop-start,7,4)*posterior[:,None]).sum(-1)
    if not np.isfinite(theta).all():
        raise FloatingPointError("The posterior exceeds finite numerical precision.")
    return theta
