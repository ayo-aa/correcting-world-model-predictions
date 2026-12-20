"""Profile an overdamped servo model from 15 Hz angle measurements.

The error is the measured joint position minus its intended position. Each
interaction supplies an exact initial state, followed by twelve noisy samples.
The fit simulates from the starting error throughout each trajectory. The
default penalties match the first two moments of the calibration uniforms.
"""
from __future__ import annotations

import numpy as np

HZ, RATIO, STEPS, DOF = 15, .1, 12, 7
SCALE = HZ*RATIO
BIAS_LIMIT = .025
LOW, HIGH = -.60, .85
G_MEAN = .1
B_VAR, G_VAR = .012**2/3, 1./12
NOISE = .001
_GRID = np.linspace(LOW, HIGH, 59)
_T = np.arange(1, STEPS+1)


def _array(x, last, label):
    x = np.asarray(x, dtype=np.float64)
    if x.shape[-len(last):] != last or not np.isfinite(x).all():
        raise ValueError(f"Expected finite {label} with trailing shape {last}.")
    return x


def _measurements(command, observed, many):
    q = _array(command, (STEPS+1, DOF), "commands")
    z = _array(observed, (STEPS+1, DOF), "measurements")
    if q.shape != z.shape or (many and (q.ndim < 3 or not q.shape[-3])):
        raise ValueError("Supply matching arrays with at least one observation sequence.")
    if not many:
        return q[..., None, :, :], z[..., None, :, :]
    return q, z


def predict(command, initial, theta):
    """Predict physical angles at t=1..12, allowing broadcastable batch axes."""
    q = _array(command, (STEPS+1, DOF), "commands")
    initial = _array(initial, (DOF,), "starting angles")
    theta = _array(theta, (2, DOF), "parameters")
    b, g = theta[..., 0, :], theta[..., 1, :]
    if (g <= -1.).any():
        raise ValueError("Physical damping must be positive.")
    rho = np.exp(-1./(SCALE*(1.+g)))
    error = initial-q[..., 0, :]
    result = []
    for t in range(1, STEPS+1):
        change = q[..., t, :]-q[..., t-1, :]
        error = rho*error+(1.-rho)*(b-g*SCALE*change)
        result.append(q[..., t, :]+error)
    return np.stack(result, axis=-2)


def _operators(g):
    """Map [e0, scaled increments] to all twelve errors at zero bias."""
    rho = np.exp(-1./(SCALE*(1.+g)))
    decay = rho[..., None]**_T
    lag = _T[None, :]-_T[:, None]
    kernel = np.where(lag >= 0, rho[..., None, None]**np.maximum(lag, 0), 0.)
    kernel *= (-g*(1.-rho))[..., None, None]
    return np.concatenate([decay[..., None, :], kernel], axis=-2), 1.-decay


# For a given g, each predicted trace is x @ A(g) + b*w(g). The sums of
# squares and cross products below preserve every tick and every reset.
_A, _W = _operators(_GRID)
_BANK = np.concatenate([(_A @ _A.transpose(0, 2, 1)).reshape(len(_GRID), -1),
                        -2.*_A.reshape(len(_GRID), -1)], axis=1).T.copy()
_LINEAR = np.concatenate([-(_A @ _W[..., None])[..., 0], _W], axis=1).T.copy()
_NORM = (_W*_W).sum(1)


def _bias(num, den):
    return np.clip(num/den, -BIAS_LIMIT, BIAS_LIMIT)


def _minimum(midpoint, step, left, center, right):
    """Interpolate a bracketed minimum, retaining endpoints at hard bounds."""
    curve = left+right-2.*center
    direction = np.sign(left-right)
    offset = np.divide(.5*(left-right), curve, out=direction, where=curve > 0.)
    return np.clip(midpoint + step*np.clip(offset, -1., 1.), LOW, HIGH)


def _fit(x, y, noise):
    # Batch axis combines layouts and joints. Sum independent interactions
    # before adding the prior exactly once per fitted pair of parameters.
    batch, n = x.shape[:2]
    lb, lg = noise**2/B_VAR, noise**2/G_VAR
    xt = x.transpose(0, 2, 1)
    sufficient = np.column_stack(((xt@x).reshape(batch, -1), (xt@y).reshape(batch, -1)))
    num = np.column_stack((x.sum(1), y.sum(1))) @ _LINEAR
    den = n*_NORM+lb
    b = _bias(num, den)
    # The omitted sum of squared observations is constant in both parameters.
    cost = sufficient@_BANK + b*(b*den-2.*num) + lg*(_GRID-G_MEAN)**2
    index = np.clip(cost.argmin(1), 1, len(_GRID)-2)
    row = np.arange(batch)
    g = _minimum(_GRID[index], _GRID[1]-_GRID[0], cost[row, index-1],
                 cost[row, index], cost[row, index+1])

    # A second, narrower profile resolves drifts well below the grid spacing.
    step = .001
    middle = np.clip(g, LOW+step, HIGH-step)
    trial = middle[:, None] + np.array([-step, 0., step])
    a, w = _operators(trial)
    err = y[:, None] - x[:, None] @ a
    num = np.einsum("bkns,bks->bk", err, w)
    den = n*(w*w).sum(-1)+lb
    b = _bias(num, den)
    value = (np.einsum("bkns,bkns->bk", err, err) + b*(b*den-2.*num)
             + lg*(trial-G_MEAN)**2)
    g = _minimum(middle, step, *value.T)
    a, w = _operators(g)
    num = np.einsum("bns,bs->b", y-x@a, w)
    b = _bias(num, n*(w*w).sum(-1)+lb)
    return np.stack((b, g), axis=-1)


def infer_many(command, observed, *, noise=NOISE):
    """Fit one [bias, fractional damping shift] for each batch of n interactions.

    Inputs have shape [..., n, 13, 7]. Each interaction resets its t0 error.
    Noise is the post-action standard deviation in radians. Zero disables the
    prior penalties for noiseless identification tests.
    """
    q, z = _measurements(command, observed, True)
    if not np.isscalar(noise) or not np.isfinite(noise) or noise < 0.:
        raise ValueError("Use a nonnegative finite sensor standard deviation.")
    leading, n = q.shape[:-3], q.shape[-3]
    x = np.concatenate([z[..., :1, :]-q[..., :1, :], SCALE*np.diff(q, axis=-2)], axis=-2)
    y = z[..., 1:, :]-q[..., 1:, :]
    # The profile grid uses a fixed amount of space per joint. Bound the
    # temporary residual array for long interaction histories as well.
    x = np.moveaxis(x, -1, -3).reshape(-1, n, STEPS+1)
    y = np.moveaxis(y, -1, -3).reshape(-1, n, STEPS)
    result = np.empty((len(x), 2))
    chunk = min(2048, max(1, 32768//n))
    for i in range(0, len(x), chunk):
        sl = slice(i, i+chunk)
        result[sl] = _fit(x[sl], y[sl], noise)
    return result.reshape(*leading, DOF, 2).swapaxes(-1, -2)


def infer(command, observed, *, noise=NOISE):
    """Fit [..., 2, 7] servo parameters from matched [..., 13, 7] traces."""
    return infer_many(*_measurements(command, observed, False), noise=noise)


def infer_offset_many(command, observed):
    """Pool median implied static offsets while holding damping nominal."""
    q, z = _measurements(command, observed, True)
    e = z-q
    decay = np.exp(-_T[:, None]/SCALE)
    implied = (e[..., 1:, :]-decay*e[..., :1, :])/(1.-decay)
    b = np.clip(np.median(implied, axis=(-3, -2)), -BIAS_LIMIT, BIAS_LIMIT)
    return np.stack((b, np.zeros_like(b)), axis=-2)


def infer_offset(command, observed):
    """Estimate only a robust static offset from a single interaction."""
    return infer_offset_many(*_measurements(command, observed, False))
