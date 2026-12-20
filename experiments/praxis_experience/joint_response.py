"""Intervene on seven simulated arm servos and independently choose a feedforward correction.

The simulator adds a constant torque proportional to the positioning offset
and changes the velocity feedback coefficient. The controller edits only
joint requests after inverse kinematics. Measured states stay untouched.
"""
from __future__ import annotations

from contextlib import contextmanager
import numpy as np

HZ=15
DOF=7
MAX_EDIT=.12
ZERO=np.zeros((2,DOF))
# First row in radians, second row is fractional change in damping.
LABELS=("ordinary","offset4","offset12","low_damping","high_damping","heterogeneous",
        "both_a","both_b","both_c")


def require(value,message):
    if not value:
        raise ValueError(message)


def pilot():
    rng=np.random.default_rng(73031)
    directions=np.sign(rng.normal(size=(4,DOF)))
    damp=rng.uniform(-.4,.6,size=(4,DOF))
    off=np.zeros(DOF)
    values=[(off,off),(.004*directions[0],off),(.012*directions[0],off),
            (off,off-.4),(off,off+.6),(off,damp[0])]
    values.extend((.008*dirs,d) for dirs,d in zip(directions[1:],damp[1:],strict=True))
    return np.asarray(values)


def valid(theta):
    a=np.asarray(theta,dtype=np.float64)
    require(a.shape==(2,DOF) and np.isfinite(a).all()
            and (abs(a[0])<=.04).all() and (a[1]>=-.75).all() and (a[1]<=1.).all(),
            "Expected bounded offsets and damping shifts on seven joints")
    return a


def inverse(theta,step,ratio):
    """Cancel the static offset and restore the velocity term for the desired ramp."""
    return (-theta[0]+theta[1]*ratio*HZ*step).clip(-MAX_EDIT,MAX_EDIT)


@contextmanager
def mechanics(arm,theta):
    """Alter physical servo parameters after the common prefix, restoring them on exit."""
    p=valid(theta)
    model=arm.model
    ids=arm.act_ids
    a=model.actuator_biasprm
    old=a[ids].copy()
    k=model.actuator_gainprm[ids,0].copy()
    require(len(ids)==DOF and np.all(k>0.) and (old[:,0]==0.).all() and
            (old[:,1]==-k).all() and np.all(old[:,2]<0.) and
            np.array_equal(arm.kv_over_kp,-old[:,2]/k) and arm.feedforward
            and (model.actuator_gaintype[ids]==0).all() and (model.actuator_biastype[ids]==1).all(),
            "This experiment requires the original 15 Hz affine arm servos")
    try:
        a[ids,0]=k*p[0]
        a[ids,2]=old[:,2]*(1.+p[1])
        yield
    finally:
        a[ids]=old


@contextmanager
def controller(arm,estimate=ZERO,policy=None):
    """Every call sees nominal commanded joints and measured responses up to that call."""
    est=valid(estimate)
    run=arm.run_substeps
    original=vars(arm).get("run_substeps")
    lo,hi=arm.model.actuator_ctrlrange[arm.act_ids].T.copy()
    ratio=arm.kv_over_kp.copy()
    records=[]
    def corrected(a,b):
        observed=arm.data.qpos[arm.qpos_adr].copy()
        request=b-a
        edit=inverse(est,request,ratio) if policy is None else np.asarray(
            policy(a.copy(),b.copy(),observed,ratio.copy()),dtype=float)
        require(edit.shape==(DOF,) and np.isfinite(edit).all() and
                (np.abs(edit)<=MAX_EDIT).all(),"Out-of-range joint correction")
        ff=ratio*request*HZ
        endpoints=np.stack((a+request/arm.substeps,b))+edit+ff
        limited=np.any((endpoints<lo)|(endpoints>hi),axis=0)
        if edit.any():
            run(a+edit,b+edit)
        else:
            run(a,b)
        records.append((a.copy(),b.copy(),edit.copy(),observed,
                        arm.data.qpos[arm.qpos_adr].copy(),limited))
    arm.run_substeps=corrected
    try:
        yield records
    finally:
        if original is None:
            del arm.run_substeps
        else:
            arm.run_substeps=original
