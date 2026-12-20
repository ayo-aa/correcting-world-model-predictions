"""Verify the schedule intervention and keep observed labels out of priors."""
import numpy as np
import pytest

from continuation_inquiry import basis, choose
from inquiry_diversity import constrained, NEW, EXAMPLE, MODES, controls
from test_continuation_learning import mock_panel


def test_rotation_and_feedback_counts():
    n = 24
    env = basis(mock_panel(n))
    order = np.random.default_rng(798).permutation(n)
    for mode in MODES:
        if "-" not in mode:
            continue
        calls = []
        def observe(i, j):
            calls.append((i, j))
            return np.zeros(3)
        s = constrained(env, order, observe, mode, 273)
        g = ((s[order]-1)//6).reshape(-1, 4)
        assert ((s > 0) & (s <= 24)).all()
        if mode.startswith("four-"):
            np.testing.assert_array_equal(np.sort(g, axis=1), np.tile(np.arange(4), (n//4, 1)))
        else:
            np.testing.assert_array_equal(np.sort(g[:, :2], axis=1), np.tile([2, 3], (n//4, 1)))
        if mode.endswith(("seen", "camera")):
            np.testing.assert_array_equal(calls, np.column_stack([order, s[order]]))
        else:
            assert not calls


def test_identity_when_innovations_vanish():
    p = mock_panel()
    b = basis(p)
    order = np.arange(12)
    phi, prior, arm = b
    def perfect(i, j):
        return arm[i, j]/(1.+np.exp(-prior[i, j]))
    for group in ("four", "half"):
        a = constrained(b, order, perfect, group+"-seen", 252)
        e = constrained(b, order, perfect, group+"-prior", 252)
        np.testing.assert_array_equal(a, e)
    with pytest.raises(ValueError):
        constrained(b, order, perfect, "free", 252)
    assert set(NEW).isdisjoint(controls.ALL) and EXAMPLE in controls.FRESH
