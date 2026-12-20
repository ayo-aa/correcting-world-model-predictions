"""Compare two purposes for a diagnostic movement in a matched experiment.

Every three-movement method starting with "third" shares the same ordinary
reach and the same second test. The action selector can see those two traces
and all proposed commands. It has no access to the future objective or to the
readings for any candidate it has yet to choose. We evaluate alternative
decisions offline after fixing the choices.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from challenge_model import (challenge, design, factors, geometry, measure, update, SMALL)
from stream_design import PRIMARY_STD, policy, prior, update as compact_update
from stream_policy import trace

LABELS = (
    "raw", "one", "two_small", "two", "two_full", "two_disagreement", "two_geometry",
    "two_pair", "two_spread", "third_repeat", "third_routine", "third_compact",
    "third_geometry", "third_uncertain", "third_disagreement", "third_disagreement_small",
    "third_disagreement_full", "third_disagreement_broad", "third_fixed", "three_pair",
    "three_spread", "three_axes",
)
ALL_OPTIONS = tuple("third_"+str(j) for j in range(1, 11))
TRIALS = LABELS+ALL_OPTIONS
SELECTION = ("two", "two_disagreement", "two_geometry", "third_compact", "third_geometry",
             "third_uncertain", "third_disagreement")
KEEP = ("two", "third_disagreement", "third_compact", "third_geometry", "three_pair", "three_spread")
COMPONENT = {"one": "small", "two_small": "small", "two_full": "full",
             "third_disagreement_small": "small", "third_disagreement_full": "full",
             "third_disagreement_broad": "broad"}


@dataclass(frozen=True)
class Proposal:
    ids: dict
    surprise: np.ndarray
    compact_risk: np.ndarray
    uncertainty: np.ndarray
    coverage: np.ndarray


class Calibration:
    """Cache factorizations of commands. No outcomes enter the cache."""

    def __init__(self, coef, start, moves, metric, sigma=PRIMARY_STD):
        self.moves = moves
        self.sigma = sigma
        self.g = metric
        self.support = design(coef, start, moves)
        self.t = trace(coef, start, moves)
        self.matrix = {}
        np.testing.assert_array_equal(self.t.baseline, self.support.base)

    def regressions(self, ids):
        ids = tuple(ids)
        if ids not in self.matrix:
            self.matrix[ids] = factors(self.support, ids, self.sigma)
        return self.matrix[ids]

    def learn(self, ids, hand, noise):
        y = measure(self.support, ids, hand, noise)
        return update(self.regressions(ids), y)

    def compact(self, state, move, hand, noise):
        d = self.t
        y = 1000.*hand[:, :2].astype(float)-d.baseline[move]+noise
        z = np.einsum("ma,m->a", d.basis[move], y.ravel())
        return compact_update(state, d.design[move], z, self.sigma)

    def first(self, observed, noise):
        compact = self.compact(prior(), 0, observed, noise)
        scores = policy(compact, self.t.design[1:11], self.g, self.sigma)
        n = int(scores["active"].argmin()+1)
        wide = self.learn((0,), observed[None], noise[None])
        h = int(challenge(wide, self.support, self.sigma).argmax()+1)
        z = int(geometry(self.moves, (0,)).argmax()+1)
        return compact, n, h, z

    def second(self, compact, n, h, z, first_trace, second_trace, noise):
        """Only two actual traces are supplied when choosing the third movement."""
        both = (0, n)
        state = self.compact(compact, n, second_trace, noise[1])
        q = policy(state, self.t.design[1:11], self.g, self.sigma)["active"]
        y = np.stack([1000.*obs[:, :2].astype(float)-self.support.base[ix]+noise[k]
                      for k, (obs, ix) in enumerate(((first_trace, 0), (second_trace, n)))])
        fit = update(self.regressions(both), y.ravel())
        np.testing.assert_allclose(fit.weights("small")[:SMALL], state.probability,
                                   atol=1.e-7, rtol=1.e-6)
        surprise = challenge(fit, self.support, self.sigma)
        _, predictive = fit.moments(self.support, "mixture")
        uncertain = predictive[1:11].mean((1, 2))
        coverage = geometry(self.moves, both)
        # Every diagnostic is admissible, including repeating the second test.
        candidate = int(surprise.argmax()+1)
        requested = dict(raw=(), one=(0,), two_small=both, two=both, two_full=both,
            two_disagreement=(0, h), two_geometry=(0, z), two_pair=(7, 9), two_spread=(7, 8),
            third_repeat=both+(n,), third_routine=both+(11,), third_compact=both+(int(q.argmin()+1),),
            third_geometry=both+(int(coverage.argmax()+1),),
            third_uncertain=both+(int(uncertain.argmax()+1),), third_disagreement=both+(candidate,),
            third_disagreement_small=both+(candidate,), third_disagreement_full=both+(candidate,),
            third_disagreement_broad=both+(candidate,), third_fixed=both+(7,),
            three_pair=(0, 7, 9), three_spread=(0, 7, 8), three_axes=(0, 2, 4))
        assert tuple(requested) == LABELS
        return Proposal(requested, surprise, q, uncertain, coverage)

    def choose(self, hand, noise):
        first = self.first(hand[0], noise[0])
        return self.second(*first, hand[0], hand[first[1]], noise[:2])

    def estimate(self, proposal, hand, noise):
        requested = dict(proposal.ids)
        requested.update({k: (0, requested["two"][1], j) for j, k in enumerate(ALL_OPTIONS, 1)})
        learned = {i: self.learn(i, hand, noise) for i in sorted(set(requested.values())) if i}
        return requested, learned

    def errors(self, ids, hand, noise):
        """RMS of the best unconstrained six-parameter fit on the observed path."""
        y = measure(self.support, ids, hand, noise)
        x = self.t.gradient[list(ids)].reshape(-1, 6)
        beta = np.linalg.lstsq(x, y, rcond=None)[0]
        return float(np.sqrt(np.mean((y-np.einsum("ni,i->n", x, beta))**2)))


def records(planner, hand, noise):
    selection = planner.choose(hand, noise)
    requested, fits = planner.estimate(selection, hand, noise)
    ids = np.full((len(TRIALS), 3), -1, dtype=int)
    for j, label in enumerate(TRIALS):
        ids[j, :len(requested[label])] = requested[label]
    stats = np.stack([selection.surprise, selection.compact_risk, selection.uncertainty, selection.coverage])
    residual = np.array([planner.errors(requested[k], hand, noise) for k in KEEP])
    weights = np.stack([fits[requested[k]].weights() for k in KEEP])
    params = np.stack([np.concatenate(fits[requested[k]].mean) for k in KEEP])
    return (ids, stats, residual, weights, params), requested, fits


def forecast(query, requested, fits):
    predictions, ready = [], {}
    for key in TRIALS:
        ii = requested[key]
        if not ii:
            predictions.append(query.base)
            continue
        family = COMPONENT.get(key, "mixture")
        if ii not in ready:
            ready[ii] = fits[ii].predictions(query)
        weights = fits[ii].weights(family)
        predictions.append(query.base+np.einsum("i,i...->...", weights, ready[ii]))
    return np.stack(predictions)
