"""Regression tests for matched experiences, posterior weights, and probe choices."""
import numpy as np
from scipy.linalg import solve
from scipy.stats import multivariate_normal
from calibration_ambiguity import programs, shifted, DYNAMICS, choose
from calibration_belief import SCALES
from calibration_map import features
from calibration_probes import POSES, free_pose
from calibration_stream import response
from challenge_model import (features_for, propagate, Regression, SMALL, measure)
from challenge_policy import Calibration
from challenge_worlds import assignment, SEEDS
from stream_worlds import SPANS, identity
from stream_design import prior


def example():
    x = np.stack([free_pose(*p) for p in (POSES[3], *POSES, POSES[5])])
    return np.concatenate((x, np.repeat(x[:, -1:], 18, axis=1)), axis=1)


def test_prediction_sensitivity():
    rng = np.random.default_rng(221)
    b = rng.normal(size=(19, 3))
    u = example()[3]
    initial = np.array([.36, 0., .49])
    _, g = response(b, initial, u[:, :12])
    np.testing.assert_allclose(propagate(b, features(u[:, :12])), g, atol=1.e-10)
    rows = features_for(b, u)
    for s, x in zip(SCALES, rows[:SMALL], strict=True):
        a = np.repeat(s, 2)
        np.testing.assert_allclose(x, g[..., a > 0]*a[a > 0], atol=1.e-9)


def test_marginal_likelihood():
    rng = np.random.default_rng(312)
    y = rng.normal(size=24)
    for dims in (0, 2, 15, 30):
        x = rng.normal(size=(24, dims))
        gram = np.einsum("ia,ja->ij", x, x)+np.eye(24)*1.4**2
        b, score = Regression.factor(x, 1.4).update(y)
        expected = np.einsum("ni,n->i", x, solve(gram, y))
        base = multivariate_normal.logpdf(y, cov=gram)+12.*np.log(2.*np.pi*1.4**2)
        np.testing.assert_allclose(score, base, atol=1.e-9)
        np.testing.assert_allclose(b, expected, atol=1.e-9)


def test_policy_is_blind_to_unused_trials():
    x = example()
    cal = Calibration(np.zeros((19, 3)), np.zeros(3), x, {"effect": np.eye(6), "position": np.eye(6)})
    hand = x.copy()
    noise = np.random.default_rng(88413).normal(0., .7, (4, 36, 2))
    a = cal.choose(hand, noise)
    original = cal.learn(a.ids["two"], hand, noise)
    changed = hand.copy()
    changed[[k for k in range(12) if k not in a.ids["two"]], :, :2] += .12
    b = cal.choose(changed, noise)
    assert a.ids == b.ids
    for k in ("surprise", "coverage", "compact_risk", "uncertainty"):
        np.testing.assert_array_equal(getattr(a, k), getattr(b, k))
    np.testing.assert_array_equal(original.weights(), cal.learn(b.ids["two"], changed, noise).weights())
    zero = measure(cal.support, (0, 3), hand, noise)
    np.testing.assert_allclose(zero, noise[:2].ravel(), atol=1.e-11)
    assert prior().mean.shape == (5, 6)


def test_assignments_and_known_ambiguity():
    prior_names = {identity(s, mode)[0] for mode in ("test", "development") for s in SPANS[mode]}
    names, _, tasks, layouts = zip(*(assignment("held", s) for s in SEEDS["held"]), strict=True)
    assert not prior_names.intersection(names) and len(set(names)) == 24
    assert len(set(layouts)) == 96 and len(set(tasks)) == 16
    assert all(tasks.count(x) == 6 for x in tasks)
    x = programs()
    a, b = (shifted(x, z) for z in DYNAMICS)
    np.testing.assert_array_equal(a[:3], b[:3])
    assert choose(x[:2], x[2:])[0] == 1
    np.testing.assert_allclose(a[3, -1, 1]-b[3, -1, 1], .0175, atol=1.e-12)
