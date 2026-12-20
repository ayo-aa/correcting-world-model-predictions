"""Plan one experiment from a history of observed hand positions.

A motion supplies two coordinates per tick. With isotropic observation noise,
a six-dimensional projection preserves every likelihood ratio between possible
calibrations. Integrate over those projected measurements when choosing the
experiment, then update using only the measured path for the chosen action.
"""
from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple
import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

from calibration_belief import Belief, GaussianPrediction, prior
from calibration_stream import response
from stream_worlds import TICKS, alternatives
from tempo_memory import TRAIN, load_command

DIM = 6
PRIMARY_STD = 1.4
SAMPLES = 128


class Projection(NamedTuple):
    design: np.ndarray
    basis: np.ndarray

    def transform(self, y):
        y = np.asarray(y, dtype=float)
        if y.shape[-1] != 2 or y.shape[-2]*2 != self.basis.shape[-2]:
            raise ValueError("Unexpected trace length")
        return np.einsum("...ma,...m->...a", self.basis, y.reshape(*y.shape[:-2], -1))


def compress(x):
    """Take a polar factorization. The design is the symmetric root of X'X."""
    x = np.asarray(x, dtype=float)
    if x.shape[-2:] != (2, DIM) or x.shape[-3] < 3 or not np.isfinite(x).all():
        raise ValueError("Expected at least three finite response matrices")
    flat = x.reshape(*x.shape[:-3], -1, DIM)
    u, s, vt = np.linalg.svd(flat, full_matrices=False)
    root = np.einsum("...ia,...i,...ib->...ab", vt, s, vt)
    return Projection(root, u @ vt)


def predict(b, design, sigma):
    """Predict a full trace in the reduced observation coordinates."""
    if sigma <= 0 or design.ndim != 3 or design.shape[-2:] != (DIM, DIM):
        raise ValueError("Invalid design or sensor scale")
    x = design[:, None]
    mean = np.einsum("cij,kj->cki", design, b.mean)
    cross = b.cov[None] @ x.swapaxes(-1, -2)
    var = x @ cross+np.eye(DIM)*sigma**2
    inv = np.linalg.inv(var)
    gain = cross @ inv
    # Joseph form keeps very small covariance matrices positive semidefinite.
    left = np.eye(DIM)-gain@x
    after = left @ b.cov[None] @ left.swapaxes(-1, -2)+sigma**2*(gain@gain.swapaxes(-1, -2))
    after = .5*(after+after.swapaxes(-1, -2))
    w = np.log(np.maximum(b.probability, 1.e-300))-.5*np.linalg.slogdet(var)[1]
    return GaussianPrediction(mean, var, inv, w, gain, after)


def conditional(b, p, y):
    if y.ndim != 3 or y.shape[0] != len(p.mean) or y.shape[2] != DIM:
        raise ValueError("Unexpected projection")
    diff = y[:, :, None, :]-p.mean[:, None]
    scaled = np.einsum("ckij,cnkj->cnki", p.precision, diff)
    log = p.normalizer[:, None]-.5*np.sum(scaled*diff, axis=-1)
    w = np.exp(log-log.max(-1, keepdims=True))
    w /= w.sum(-1, keepdims=True)
    mu = b.mean[None, None]+np.einsum("ckia,cnka->cnki", p.gain, diff)
    return w, mu


def update(b, x, y, sigma=PRIMARY_STD):
    p = predict(b, x[None], sigma)
    w, mu = conditional(b, p, y[None, None])
    return Belief(w[0, 0], mu[0, 0], p.posterior[0])


@lru_cache(maxsize=10)
def rule(n, seed=846113):
    if n < 2 or n & (n-1):
        raise ValueError("The integration count must be a power of two")
    z = qmc.Sobol(DIM, scramble=True, seed=seed).random_base2(n.bit_length()-1)
    q = ndtri(z)
    if not np.isfinite(q).all():
        raise ValueError("Non-finite integration point")
    return q


def variance(b, designs, sigma=PRIMARY_STD, samples=SAMPLES):
    """Return the expected posterior covariance after each candidate.

    First average the covariance conditional on a particular physical model
    exactly. Then integrate the disagreement of conditional means using the
    same scrambled Sobol points for all prospective movements and models.
    """
    p = predict(b, designs, sigma)
    result = np.einsum("k,ckij->cij", b.probability, p.posterior)
    if (b.probability > 1.e-14).sum() == 1:
        return result
    z = rule(samples)
    active = b.probability > 1.e-14
    v = np.linalg.cholesky(p.cov[:, active])
    obs = p.mean[:, active, None]+np.einsum("ckij,nj->ckni", v, z)
    prob = np.repeat(b.probability[active], samples)/samples
    w, mu = conditional(b, p, obs.reshape(len(designs), -1, DIM))
    d = mu - np.einsum("cnk,cnkj->cnj", w, mu)[:, :, None]
    weighted = d*(w*prob[None, :, None])[..., None]
    return result+np.einsum("cnki,cnkj->cij", d, weighted)


def risk(cov, metric):
    return np.einsum("...ij,ji->...", cov, metric)


def uncertainty(b, x):
    return np.einsum("cai,ij,caj->c", x, b.variance(), x)


def total_information(b, x, sigma=PRIMARY_STD):
    # This control uses a single Gaussian with the same covariance.
    g = x@b.variance()@x.swapaxes(-1, -2)
    return .5*np.linalg.slogdet(np.eye(DIM)+g/sigma**2)[1]


def second_precommit(grad):
    """Select without access to the first measurement or the target task."""
    first = np.broadcast_to(grad[0], grad[1:11].shape)
    return compress(np.concatenate((first, grad[1:11]), axis=1)).design


def metrics(root, model):
    """Use only training commands to value future alternate movements.

    Apply the same six perturbations to first reaches of the training tapes.
    Hold the last pose to extend 21 commands to 24. Half the alternatives
    form the positive side of a pair and half form the negative side.
    """
    ds = []
    for name in TRAIN:
        u, hand, _ = load_command(root, name)
        v = np.concatenate([u, np.repeat(u[-1:], TICKS-len(u), axis=0)])
        qs = alternatives(v)[1:]
        ds.append(np.stack([response(model, hand[0], q[:, :12])[1] for q in qs]))
    bank = np.array(ds)
    effect = bank[:, ::2]-bank[:, 1::2]
    def moment(d):
        a = d.reshape(-1, 2, DIM)
        return np.einsum("nai,naj->ij", a, a)/len(a)
    return {"effect": moment(effect), "position": moment(bank)}


def policy(b, d, g, sigma=PRIMARY_STD, samples=SAMPLES):
    cov = variance(b, d, sigma, samples)
    return dict(active=risk(cov, g["effect"]), absolute=risk(cov, g["position"]),
                uncertain=-uncertainty(b, d), information=-total_information(b, d, sigma))


def precommit(gradient, g, sigma=PRIMARY_STD, samples=SAMPLES):
    return policy(prior(), second_precommit(gradient), g, sigma, samples)["active"]
