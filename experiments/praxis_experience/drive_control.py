"""Choose bounded gripper commands to track the desired closure at a delayed wrist.

Every candidate tracks with one assumed arm delay and one response model.
The final control minimizes mean squared tracking error across the entire
model set. Only the currently available twelve requests enter each solve.
"""
from __future__ import annotations

from itertools import product
import numpy as np

from drive_response import DELAYS, REGIMES

STEPS, ITERATIONS, PENALTY = 12, 24, .0025
HYPOTHESES = tuple(product(DELAYS,REGIMES))


def response_loss(u, initial, rates, desired):
    """Return tracking cost, its derivative with respect to u, and terminal filter state."""
    g = np.empty_like(u)
    scale = np.empty_like(u)
    prev = initial
    for k in range(u.shape[1]):
        gain = np.where(u[:,k]>=prev,rates[:,0],rates[:,1])
        prev = np.where(gain==1.,u[:,k],prev+gain*(u[:,k]-prev))
        scale[:,k] = gain
        g[:,k] = prev
    residual = g-desired
    bias = u-desired
    cost = .5*((residual**2).sum(1)+PENALTY*(bias**2).sum(1))
    grad = np.empty_like(u)
    adj = 0.
    for k in reversed(range(u.shape[1])):
        adj = adj+residual[:,k]
        grad[:,k] = adj*scale[:,k]+PENALTY*bias[:,k]
        adj = adj*(1.-scale[:,k])
    return cost,grad,prev


def optimize(initial,rates,desired,shared=False):
    """Use projected descent and retain the lowest objective, including the unedited target."""
    u = desired.copy()
    if shared:
        u[:] = desired.mean(0)
    best = u.copy()
    loss = np.full(len(u),np.inf)
    final = initial.copy()
    for _ in range(ITERATIONS+1):
        value,grad,end = response_loss(u,initial,rates,desired)
        if shared:
            value[:] = value.mean()
            grad[:] = grad.mean(0)
        use = value<loss
        loss[use] = value[use]
        best[use] = u[use]
        final[use] = end[use]
        u = (u-.68*grad).clip(0.,1.)
    return best,final


def compile_plan(past,request,shared):
    history = np.asarray(past)
    v = np.asarray(request)
    if (history.ndim!=2 or history.shape[1]!=13 or len(history)<max(DELAYS)
            or v.ndim!=2 or v.shape[1]!=13 or len(v)<1 or not np.isfinite(v).all()
            or not np.isfinite(history).all()):
        raise ValueError("Use finite arm and finger command arrays with the required history.")
    grip = np.concatenate([history[:,12],v[:,12]]).astype(float)
    if grip.min()<0. or grip.max()>1.:
        raise ValueError("The planned closures must lie in [0,1].")
    rates = np.asarray([r for _,r in HYPOTHESES],dtype=float)
    delays = np.asarray([d for d,_ in HYPOTHESES])
    x = np.full(len(delays),grip[len(history)-1])
    result = np.broadcast_to(v,(len(delays),*v.shape)).copy()
    for start in range(0,len(v),STEPS):
        stop = min(start+STEPS,len(v))
        target = grip[len(history)+np.arange(start,stop)[None,:]-delays[:,None]]
        new,x = optimize(x,rates,target,shared)
        result[:,start:stop,12] = new
    if shared:
        np.testing.assert_array_equal(result,np.broadcast_to(result[0],result.shape))
        return result[0]
    np.testing.assert_array_equal(result[0],v)
    return result.reshape(len(DELAYS),len(REGIMES),*v.shape)


def menu(past, request):
    return compile_plan(past,request,False)


def robust(past, request):
    return compile_plan(past,request,True)
