"""Check the acquisition and prediction boundaries of the error library."""
import numpy as np
import pytest

import error_memory as m
from risk_audit import rank
from test_measured_feedback import setup
from test_spectrum_inquiry import cases


def test_repeated_and_independent_readings_share_predictions():
    x = np.array([[[0., 1., 11., 13.]]])
    y = x+1.
    a, b = m.price(x, y)
    assert a.item() == 0. and b.item() == 6./16.
    assert m.price(x, y[..., ::-1])[1].item() == b.item()
    with pytest.raises(ValueError):
        m.price(x, y[:, :, :2])


def test_same_attempts_different_reference_states_and_no_other_outcomes():
    seed, n = 987, 35
    tr = m.Inputs.build(cases(n))
    q = m.Query.build(setup(7), np.zeros((7, 7, 3)))
    a, b = m.assignment(n, seed)
    assert len(a) == len(b) == n//2 and not set(a) & set(b)
    choices = m.changes(n, "local", seed)
    movements = np.random.default_rng(5).normal(size=(n, 10, 3))
    for same in (True, False):
        ok = np.ones((n, 10), bool)
        ok[a[0], choices[a[0]]] = False
        full = dict(ok=ok, motion=movements)
        out, count = m.recall(tr, full, choices, q, seed, same)
        assert count == 16
        observed = np.full_like(movements, np.nan)
        observed[a, choices[a]] = movements[a, choices[a]]
        ref = a if same else b
        observed[ref, 0] = movements[ref, 0]
        observed[a[0], choices[a[0]]] = np.nan
        test, nnew = m.recall(tr, dict(ok=ok, motion=observed), choices, q, seed, same)
        for k in out:
            np.testing.assert_array_equal(test[k], out[k])
        assert count == nnew


def test_fractional_boundary_is_weighted_and_invariant_to_permutation():
    a = np.array([0., 0., .5, 1.])
    b = np.array([1., 1., 1., 0.])
    w = np.array([.5, .1, .2, .2])
    f = rank(a, b, w, .3)
    np.testing.assert_allclose(f, [.5, .5, 0., 0.])
    np.testing.assert_allclose(rank(a[::-1], b[::-1], w[::-1], .3), f[::-1])
    np.testing.assert_allclose(rank(a, b, w, 1.), 1.)
    with pytest.raises(ValueError):
        rank(a, b, w*.6, .8)


def test_veto_and_ties():
    q = m.Query.build(setup(4), np.zeros((4, 7, 3)))
    actual = np.ones_like(q.mean)*5.
    actual[:, :, 0] = 0.
    quality = m.quality(q, actual, np.ones((4, 7)))
    np.testing.assert_array_equal(quality["brier"], 0.)
    np.testing.assert_array_equal(quality["net"], 0.)
    np.testing.assert_array_equal(quality["change"], False)
    with pytest.raises(ValueError):
        m.lookup(actual, np.full((4, 2), -1))
