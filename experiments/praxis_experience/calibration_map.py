"""Planar command perturbations for evaluating transfer of movement calibration.

The simulator executes each command after a hidden transformation in the
horizontal plane. The translation is relative to the nominal home command.
Two terms scale and rotate motion around home. Another two describe a
wrist-dependent offset. These synthetic interventions emulate systematic
position errors at the command interface. No hardware data are assumed.

Coordinates are in meters in commands, millimeters in residuals, and
dimensionless in the design matrix. The coefficient of a linear position
feature represents the change in millimeters at 200 mm from home.
"""
from __future__ import annotations
import numpy as np

HOME=np.array([.35970336,0.])
R0=np.array([[1.,1.],[1.,-1.]])/np.sqrt(2.)
UNIT=.200
PARAMETERS=("base_x","base_y","extension","turn","wrist_x","wrist_y")
FAMILIES=("normal","base","reach","wrist","mixed","radial")
J=np.array([[0.,-1.],[1.,0.]])
LIMIT=40.


def features(u):
    """Return the two planar response rows for every requested pose."""
    x=np.asarray(u,dtype=float)
    if x.shape[-1]!=12 or not np.isfinite(x).all():raise ValueError("Expected finite poses")
    p=(x[...,:2]-HOME)/UNIT
    r=x[...,3:].reshape(*x.shape[:-1],3,3)[...,:2,:2]
    ones=np.broadcast_to(np.eye(2),r.shape)
    return np.concatenate([ones,p[...,None],np.einsum("ij,...j->...i",J,p)[...,None],r-R0],-1)


def residual(u,beta,radial=False):
    """Apply the withheld quadratic reach effect only when requested."""
    a=features(u)
    if radial:
        length=np.linalg.norm(a[...,2],axis=-1)
        a[...,2:4]*=length[...,None,None]
    return np.einsum("...ij,...j->...i",a,beta)


def transmit(u,beta,radial=False):
    """Apply an environment change to the command sent to the simulator."""
    y=np.asarray(u,dtype=float).copy()
    y[...,:2]+=residual(u,beta,radial)/1000.
    return y


def inverse(u,beta,limit=LIMIT,radial=False):
    """Solve for the requested command, using only the estimated coefficients.

    Linear changes use an analytic inverse. The radial extension uses a
    fixed-point solve for an offline check with the true mechanism supplied.
    Bound the change to each command by the indicated distance in mm.
    """
    z=np.asarray(u,dtype=float).copy()
    b=np.asarray(beta,dtype=float)
    if b.shape!=(6,) or not np.isfinite(b).all():raise ValueError("Expected one finite calibration")
    if radial:
        est=z.copy()
        for _ in range(24):
            err=residual(est,b,True)
            est[...,:2]=z[...,:2]-.001*err
        effect=1000.*(z[...,:2]-est[...,:2])
    else:
        a=(1.+b[2]/(1000*UNIT))*np.eye(2)+b[3]/(1000*UNIT)*J
        if np.linalg.cond(a)>1.e6:raise ValueError("Ill-conditioned calibration")
        effect=np.einsum("ij,...j->...i",np.linalg.inv(a),residual(z,b))
    size=np.linalg.norm(effect,axis=-1,keepdims=True)
    z[...,:2]-=.001*effect*np.minimum(1.,limit/size.clip(1.e-10))
    return z


def regime(seed,family):
    """Sample a continuous setting. The normal family always returns zero offsets."""
    if family not in FAMILIES:raise KeyError(family)
    rng=np.random.default_rng([906711,seed,FAMILIES.index(family)])
    def disk(lo,hi):
        theta=rng.uniform(-np.pi,np.pi)
        return rng.uniform(lo,hi)*np.array([np.cos(theta),np.sin(theta)])
    b=np.zeros(6)
    if family=="base":b[:2]=disk(7.,17.)
    if family=="reach":b[2:4]=disk(8.,15.)
    if family=="wrist":b[4:]=disk(13.,25.)
    if family=="mixed":b=np.r_[disk(3.,8.),disk(4.,10.),disk(6.,15.)]
    if family=="radial":b=np.r_[disk(1.,5.),disk(4.,8.),np.zeros(2)]
    return b,family=="radial"
