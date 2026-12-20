"""Retrieve errors measured on earlier actions to assess one proposed change.

The first policy observes two movements from the same simulator state. A
second observes each movement in a different state. Both request the same
number of camera readings and use the same distribution of interventions.
The model must price the change before it sees a new outcome.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.spatial.distance import cdist

from motion_baseline import evidence, rule
from paired_risk import Forecast, mechanisms, prior, take, LIMIT, MARGIN, TOLERANCE
from spectrum_inquiry import context

K = 16
RATES = (1, 2, 3, 8, 9)


def lookup(values, actions):
    if values.ndim < 2 or actions.ndim < 1 or len(values) != len(actions):
        raise ValueError("Check state and action axes")
    if not np.issubdtype(actions.dtype, np.integer) or actions.min() < 0 or actions.max() >= values.shape[1]:
        raise ValueError("Invalid movement number")
    return values[np.arange(len(actions)).reshape((len(actions),)+(1,)*(actions.ndim-1)), actions]


@dataclass(frozen=True)
class Inputs:
    initial: np.ndarray
    pair: np.ndarray
    end: np.ndarray

    @classmethod
    def build(cls, x):
        # Compare the proposed change with the original in a common camera frame.
        state = context(x, False)
        y = rule(x)["fall"]
        u, g = x["request"], x["finger"]
        n, actions = g.shape[:2]
        a = evidence(x)
        geometry = np.linalg.norm(a["relative"][:, None, None]-u, axis=-1)
        common = np.column_stack([state, np.tanh(y[:, 0]/50.), np.tanh(geometry[:, 0].min(1)/35.)])
        def flatten(z):
            return z.reshape(n, actions, -1)
        delta = g-g[:, :1]
        x0 = np.broadcast_to(common[:, None], (n, actions, common.shape[1]))
        # Saturate distant changes. Keep the sign of small displacements.
        features = np.concatenate([x0, np.tanh((u[:, :, -1]-u[:, :1, -1])/9.),
            np.tanh((y-y[:, :1])/10.), np.tanh(delta[:, :, [0, 5, 11]]/.2),
            flatten(np.tanh(delta.mean(-1)/.15)), flatten(np.tanh(abs(delta).max(-1)/.2)),
            flatten(np.tanh(geometry.min(-1)/35.))], axis=-1)
        if not np.isfinite(features).all():
            raise ValueError("Nonfinite retrieval feature")
        return cls(common, features, y)


@dataclass(frozen=True)
class Query:
    best: np.ndarray
    improvement: np.ndarray
    mean: np.ndarray
    shared: np.ndarray
    independent: np.ndarray
    support: np.ndarray
    goals: np.ndarray
    state: Inputs

    @classmethod
    def build(cls, x, goals):
        sim = Forecast.build(mechanisms(x), goals)
        f = sim.price(prior(len(goals)))
        best = f.mean[:, :, 1:].argmin(2)+1
        gain = f.mean[:, :, 0]-take(f.mean, best)
        return cls(best, gain, f.mean, take(f.shared, best), take(f.independent, best),
                   take(sim.paired.any(-1), best-1), goals.copy(), Inputs.build(x))


def assignment(n, seed):
    """Assign one common group of changed movements and two possible reference groups."""
    ids = np.random.default_rng(seed+26852).permutation(n)
    k = n//2
    return ids[:k], ids[k:2*k]


def changes(n, design, seed):
    if design == "local":
        return np.random.default_rng(seed+7511).choice(RATES, size=n)
    if design == "wide":
        return np.random.default_rng(seed+7511).integers(1, 10, size=n)
    if design == "arm":
        return np.ones(n, int)
    raise ValueError("Unknown exploration schedule")


def closest(past, query, k=K):
    if not 1 <= k <= len(past) or past.ndim != 2 or past.shape[1] != query.shape[-1]:
        raise ValueError("Check the number of eligible memories")
    d = cdist(query.reshape(-1, query.shape[-1]), past, "sqeuclidean")
    j = np.argpartition(d, k-1, axis=1)[:, :k]
    return j.reshape(*query.shape[:-1], k)


def price(base, changed):
    """Evaluate identical empirical marginals with and without observed pairing."""
    if base.shape != changed.shape or base.ndim != 3 or not np.isfinite([base, changed]).all():
        raise ValueError("Match every observation of each candidate with an incumbent")
    paired = (changed-base > TOLERANCE).mean(-1)
    crossed = (changed[..., :, None]-base[..., None, :] > TOLERANCE).mean((-2, -1))
    return paired, crossed


def recall(train, readings, actions, query, seed, same, k=K):
    """Both policies observe exactly half the changed trials and half the references.

    The paired sensor policy has access to two outcomes from the same state.
    The other exchanges only the reference states. A separate crossed control
    retains exactly the observations from the paired policy and permutes them.
    """
    n = len(train.initial)
    changed, unused = assignment(n, seed)
    baseline = changed if same else unused
    if actions.shape != (n,) or actions.dtype.kind not in "iu" or np.any(actions <= 0) or np.any(actions >= 10):
        raise ValueError("Choose exactly one replacement per training state")
    ok, y = readings["ok"], readings["motion"]
    if ok.shape != (n, 10) or ok.dtype != bool or y.shape != (n, 10, 3):
        raise ValueError("Supply camera measurements for the ten training commands")
    variants = actions[changed]
    keep = ok[changed, variants] & ok[baseline, 0]
    changed, baseline, variants = changed[keep], baseline[keep], variants[keep]
    delta = y[changed, variants]-train.end[changed, variants]
    original = y[baseline, 0]-train.end[baseline, 0]
    if not np.isfinite([original, delta]).all():
        raise ValueError("Invalid motion observations")
    pos = closest(train.pair[changed, variants], lookup(query.state.pair, query.best), k)
    if same:
        ref = pos
    else:
        ref = np.broadcast_to(closest(train.initial[baseline], query.state.initial, k)[:, None], pos.shape)
    a = query.state.end[:, 0, None, None, :]+original[ref]
    b = lookup(query.state.end, query.best)[:, :, None, :]+delta[pos]
    def loss(z):
        return np.linalg.norm(z-query.goals[:, :, None], axis=-1)
    p, crossed = price(loss(a), loss(b))
    # An error assumed common to the two movements shifts both endpoints equally.
    common, _ = price(loss(a), loss(lookup(query.state.end, query.best)[:, :, None, :]+original[ref]))
    out = dict(common=common, paired=p, shuffled=crossed) if same else dict(unpaired=crossed)
    return out, len(changed)


def quality(q, actual, risk):
    """Review a fixed, untrained proposal with a learned or prescribed veto."""
    if risk.shape != q.best.shape or not np.isfinite(risk).all() or risk.min() < 0 or risk.max() > 1.:
        raise ValueError("Invalid risk score")
    event = actual[:, :, 0]-take(actual, q.best)
    worse = event < -TOLERANCE
    change = (q.improvement > 0.) & (risk <= LIMIT)
    gain = change*event
    drop = actual[:, :, 0]-actual.min(2)
    return dict(brier=(risk-worse)**2, forecast=risk, happened=worse, uncovered=worse & ~q.support,
                hidden_score=(risk-worse)**2*(~q.support), hidden_risk=risk*(~q.support),
                covered=(~q.support), hidden_veto=(~q.support) & (risk > LIMIT),
                hidden_prevented=(~q.support) & worse & (risk > LIMIT), change=change, net=gain,
                distance=drop-gain, harm=gain < -TOLERANCE, benefit=gain > TOLERANCE,
                margin_change=(q.improvement > MARGIN) & change,
                margin_distance=drop-gain*(q.improvement > MARGIN),
                margin_harm=(gain < -TOLERANCE) & (q.improvement > MARGIN))
