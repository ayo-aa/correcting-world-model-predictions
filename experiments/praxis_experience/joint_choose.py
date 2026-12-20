"""Choose an arm probe by expected precision of a future control correction.

Only the candidate joint ramps, measured starting angles and ordinary fitting
ramps enter the first choice. Each second probe starts from the same reset.
"""
from __future__ import annotations

import numpy as np

from joint_identify import B_VAR, DOF, G_MEAN, G_VAR, NOISE, SCALE, STEPS


def _sensitivities(commands, initial, theta):
    """Return derivatives of predicted position at each post-action tick.

    The initial error is observed and independent of the two fitted parameters.
    The commanded ramps are fixed when differentiating the response.
    """
    b, g = theta[:, 0, None], theta[:, 1, None]
    rho = np.exp(-1./(SCALE*(1.+g)))
    drho = rho/(SCALE*(1.+g)**2)
    error = initial[:, None]-commands[:, :, 0]
    db, dg = np.zeros_like(error), np.zeros_like(error)
    jac = np.empty((*commands.shape[:2], STEPS, DOF, 2))
    for t in range(STEPS):
        change = SCALE*(commands[:, :, t+1]-commands[:, :, t])
        equilibrium = b-g*change
        db = rho*db+(1.-rho)
        dg = rho*dg+drho*(error-equilibrium)-(1.-rho)*change
        error = rho*error+(1.-rho)*equilibrium
        jac[:, :, t, :, 0], jac[:, :, t, :, 1] = db, dg
    return jac


def risk(commands, initial, reference, *, second=False, theta=None):
    """Return expected summed squared correction error in rad² for each option.

    We approximate the parameter posterior by local Gaussian regression and
    average the variance of -b + 1.5*g*delta_q across all fitting ticks. A
    second interaction adds independent information after the ordinary probe.
    For a known first estimate, both Jacobians use that same expansion point.
    """
    q, start, ref = (np.asarray(x, dtype=float) for x in (commands, initial, reference))
    if (q.ndim != 4 or q.shape[1:] != (6, STEPS+1, DOF) or start.shape != (len(q), DOF)
            or ref.ndim != 3 or ref.shape[1:] != (STEPS+1, DOF) or not len(ref)
            or not all(np.isfinite(x).all() for x in (q, start, ref))):
        raise ValueError("Supply six finite joint ramps per layout, starting angles and ordinary fitting ramps.")
    if theta is None:
        theta = np.zeros((len(q), 2, DOF))
        theta[:, 1] = G_MEAN
    else:
        theta = np.asarray(theta, dtype=float)
        if (not second or theta.shape != (len(q), 2, DOF) or not np.isfinite(theta).all()
                or np.any(theta[:, 1] <= -1.)):
            raise ValueError("Only the second choice accepts an estimate with positive physical damping.")
    jac = _sensitivities(q, start, theta)
    info = np.einsum("nptji,nptjk->npjik", jac, jac)/NOISE**2
    if second:
        info = info + info[:, :1]  # Option zero repeats ordinary with fresh sensor noise.
    a = info[..., 0, 0] + 1./B_VAR
    b = info[..., 0, 1]
    d = info[..., 1, 1] + 1./G_VAR
    v = SCALE*np.diff(ref, axis=1)
    # For precision [[a,b],[b,d]], propagate the full covariance including
    # the cross term. Each of the seven actuator edits has the same weight.
    variance = (d+2.*b*v.mean((0, 1))+a*(v*v).mean((0, 1)))/(a*d-b*b)
    return variance.sum(-1)


def choose(commands, initial, reference):
    """Select one probe per layout before observing any post-action response."""
    return risk(commands, initial, reference).argmin(axis=1)


def choose_second(commands, initial, reference, theta=None):
    """Select a second probe after ordinary, optionally using its fitted estimate."""
    return risk(commands, initial, reference, second=True, theta=theta).argmin(axis=1)
