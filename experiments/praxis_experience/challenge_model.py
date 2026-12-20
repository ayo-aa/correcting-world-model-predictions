"""Check a compact arm model against a larger family of command responses.

Each model predicts a correction to the ordinary trajectory of the hand.
The small models assume a common planar scale, rotation and wrist offset.
The larger models can learn independent responses to command coordinates,
products of coordinates, and recent changes in the command. All regression
coefficients are estimated from the observed motions in the current setting.
Marginal likelihood assigns weight to the competing descriptions.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.special import softmax
from scipy.linalg import cho_factor, cho_solve

from calibration_belief import SCALES
from calibration_map import HOME, UNIT, R0, features
from calibration_stream import nominal
from stream_design import PRIMARY_STD
from tempo_memory import LAGS

MODELS = ("normal", "base", "reach", "wrist", "combined", "position", "static",
          "polynomial", "history", "full")
SMALL = len(SCALES)
PRIOR = np.array([.16]*5+[.04]*5)
HISTORY = 3


def independent(q):
    """Allow the contributions of every input to x and y to differ."""
    return np.einsum("tm,ij->timj", q, np.eye(2)).reshape(len(q), 2, -1)


def raw_features(u):
    """Return response columns scaled by coefficient prior standard deviations.

    The standard deviations express changes in mm for normalized input units.
    The last group uses raw target increments, also in mm per control tick.
    """
    u = np.asarray(u, float)
    small = features(u[:, :12])
    rows = []
    for s in SCALES:
        scale = np.repeat(s, 2)
        valid = scale > 0
        rows.append(small[..., valid]*scale[valid])
    p = (u[:, :2]-HOME)/UNIT
    r = (u[:, 3:12].reshape(-1, 3, 3)[:, :2, :2]-R0).reshape(len(u), 4)
    pos = np.column_stack((np.full(len(u), 5.), p*7.))
    linear = np.column_stack((pos, r*8.))
    quadratic = np.column_stack((p**2, p[:, 0]*p[:, 1],
                                (p[:, :, None]*r[:, None, :]).reshape(len(p), -1)))
    rich = np.column_stack((linear, 4.*quadratic))
    vel = 1000.*np.diff(u[:, :2], axis=0, prepend=u[:1, :2])
    ids = np.arange(len(u))[:, None]-np.arange(HISTORY)[None]
    time = vel[ids.clip(0)].reshape(len(u), -1)
    rows.extend(independent(x) for x in
                (pos, linear, rich, np.column_stack((linear, time)), np.column_stack((rich, time))))
    assert len(rows) == len(MODELS)
    return rows


def propagate(coef, change):
    """Pass a perturbation in mm through the fitted linear hand response."""
    ix = np.arange(len(change))[:, None]-np.arange(LAGS)[None]
    now = np.where((ix >= 0)[:, :, None, None], change[ix.clip(0)], 0.)
    diff = np.diff(np.concatenate([now, np.zeros_like(now[:, :1])], axis=1), axis=1)
    weights = coef[1:, :2].reshape(LAGS, 3, 2)[:, :2]
    return change-np.einsum("tkid,kio->tod", diff, weights)


def features_for(coef, commands):
    parts = raw_features(commands)
    cuts = np.cumsum([a.shape[-1] for a in parts])
    z = propagate(coef, np.concatenate(parts, axis=2))
    return np.split(z, cuts[:-1], axis=2)


@dataclass(frozen=True)
class Design:
    base: np.ndarray
    columns: tuple

    def select(self, ids):
        return tuple(x[list(ids)].reshape(len(ids)*self.base.shape[1]*2, x.shape[-1]) for x in self.columns)


def design(coef, start, movements):
    base = np.stack([nominal(coef, start, v) for v in movements])
    items = [features_for(coef, v) for v in movements]
    return Design(base, tuple(np.stack(z) for z in zip(*items, strict=True)))


@dataclass(frozen=True)
class Regression:
    x: np.ndarray
    variance: np.ndarray
    gain: np.ndarray
    normalizer: float
    sigma: float

    @classmethod
    def factor(cls, x, sigma):
        if sigma <= 0 or x.ndim != 2:
            raise ValueError("Invalid design")
        gram = np.einsum("na,nb->ab", x, x)/sigma**2+np.eye(x.shape[1])
        if x.shape[1]:
            factor, lower = cho_factor(gram, lower=True)
            variance = cho_solve((factor, lower), np.eye(len(factor)))
            normalizer = -float(np.log(np.diag(factor)).sum())
        else:
            variance = np.zeros((0, 0))
            normalizer = 0.
        gain = np.einsum("ab,nb->an", variance, x)/sigma**2
        return cls(x, variance, gain, normalizer, sigma)

    def update(self, y):
        b = np.einsum("an,n->a", self.gain, y)
        r = y-np.einsum("na,a->n", self.x, b)
        return b, self.normalizer-.5*(np.sum(r*r)/self.sigma**2+np.sum(b*b))


@dataclass(frozen=True)
class Fit:
    mean: tuple
    variance: tuple
    log_likelihood: np.ndarray

    def weights(self, family="mixture"):
        s = self.log_likelihood+np.log(PRIOR)
        if family == "small":
            s[SMALL:] = -np.inf
        elif family == "broad":
            s[:SMALL] = -np.inf
        elif family == "full":
            s[:-1] = -np.inf
        elif family != "mixture":
            raise ValueError(family)
        return softmax(s)

    def predictions(self, data):
        return np.stack([np.einsum("...i,i->...", x, b)
                        for x, b in zip(data.columns, self.mean, strict=True)])

    def predict(self, data, family="mixture"):
        return data.base+np.einsum("i,i...->...", self.weights(family), self.predictions(data))

    def moments(self, data, family):
        mu = self.predictions(data)
        var = np.stack([np.einsum("...i,...i->...", np.einsum("...i,ij->...j", x, v), x)
                         for x, v in zip(data.columns, self.variance, strict=True)])
        w = self.weights(family)
        center = np.einsum("i,i...->...", w, mu)
        return center, np.einsum("i,i...->...", w, var+(mu-center[None])**2)


def factors(data, ids, sigma=PRIMARY_STD):
    return tuple(Regression.factor(x, sigma) for x in data.select(ids))


def measure(data, ids, hand, noise):
    """Only measurements at the selected movement indices are extracted."""
    result = np.stack([1000.*hand[i, :, :2].astype(float)-data.base[i]+noise[j]
                       for j, i in enumerate(ids)])
    return result.reshape(-1)


def update(regressions, y):
    means, evidence = zip(*(r.update(y) for r in regressions), strict=True)
    return Fit(means, tuple(r.variance for r in regressions), np.array(evidence))


def challenge(fit, data, sigma=PRIMARY_STD):
    """Rank prospective motions by disagreement with the current assumptions.

    A high score identifies a direction where the larger model predicts a
    different or more variable response, while the compact model claims
    precision. Treat individual readings as marginal tests when ranking
    experiments. The estimator still uses the joint likelihood of the trace.
    """
    mean, var = fit.moments(data, "small")
    other, spread = fit.moments(data, "broad")
    s = ((mean-other)**2+spread)/(sigma**2+var)
    return s[1:11].mean((1, 2))


def geometry(commands, existing):
    """Use the direction along which previous command paths moved least."""
    p = (commands[..., :2]-HOME)/UNIT
    _, _, vt = np.linalg.svd(p[list(existing)].reshape(-1, 2), full_matrices=False)
    return np.square(np.einsum("ctd,d->ct", p[1:11], vt[-1])).sum(axis=1)
