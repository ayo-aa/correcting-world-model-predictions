"""Controlled command interface for an arm delay and unequal finger response rates.

At the switch, seed the queue from real commands. The additional filter tracks
requested finger closure. Contact with an object can stop the measured aperture
from changing. The simulator retains its own actuator and contacts.
"""
from __future__ import annotations

import numpy as np

DELAYS = (0,2,4)
# Each coefficient is the fraction of the command discrepancy resolved per tick.
# First component is closing (increasing the scalar). Second is opening.
REGIMES = ((1.,1.),(.25,1.),(1.,.25),(.25,.25))


def validate_rates(rates):
    a = np.asarray(rates,dtype=float)
    if a.shape!=(2,) or not np.isfinite(a).all() or np.any((a<=0.)|(a>1.)):
        raise ValueError("Supply closing and opening rates in (0, 1].")
    return tuple(map(float,a))


def response(previous, target, rates):
    """Exact identity at unit rate, with saturation at the controller bounds."""
    close,opening=validate_rates(rates)
    if not (np.isfinite(previous) and 0.<=previous<=1. and np.isfinite(target)):
        raise ValueError("Invalid gripper command or state")
    v = float(np.clip(target,0.,1.))
    rate = close if v>=previous else opening
    return v if rate==1. else float(previous+(v-previous)*rate)


def filter_commands(initial, commands, rates):
    close,opening=validate_rates(rates)
    targets=np.asarray(commands,dtype=float)
    if targets.ndim!=1 or not (0.<=initial<=1. and np.isfinite(targets).all()):
        raise ValueError("Expected one finite sequence and an initial closure in [0,1].")
    targets=targets.clip(0.,1.)
    if close==opening==1.:
        return targets
    x=float(initial)
    out=np.empty_like(targets)
    for j,u in enumerate(targets):
        rate = close if u>=x else opening
        x = u if rate==1. else x+rate*(u-x)
        out[j]=x
    return out


def transmit(past, request, d, rates):
    """Apply the new response to an entire post-switch request sequence once."""
    hist,plan=np.asarray(past),np.asarray(request)
    if (not isinstance(d,(int,np.integer)) or hist.ndim!=2 or plan.ndim!=2
            or hist.shape[1]!=13 or plan.shape[1]!=13 or len(hist)<max(1,d)
            or d<0 or not len(plan) or not np.isfinite(hist).all() or not np.isfinite(plan).all()):
        raise ValueError("Expected finite command rows and a sufficient prefix")
    actual=plan.astype(np.float64,copy=True)
    if d:
        actual[:,:12]=np.concatenate([hist[-d:,:12],plan[:,:12]],axis=0)[:len(plan)]
    actual[:,12]=filter_commands(float(np.clip(hist[-1,12],0.,1.)),plan[:,12],rates)
    return actual
