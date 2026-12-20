"""Check training exposure invariance and the contrast loss."""
import numpy as np
import pytest

from continuation_coverage import allocations, aligned_targets, candidate_state, predictors
from response_score import outcomes
from test_continuation_learning import mock_panel


def test_matched_counts():
    t = allocations(1020, 633)
    assert len(t["all"][0]) == 25500
    for name, width in (("arm", 2), ("grip", 2), ("both", 4)):
        same, a = t[name+"-paired"]
        wide, b = t[name+"-wide"]
        np.testing.assert_array_equal(a, b)
        assert len(a) == 1020 and np.min(a) == (1 if name == "arm" else 13)
        np.testing.assert_array_equal(np.sort(wide), np.arange(1020))
        assert len(np.unique(same)) == 1020//width
        assert len(np.unique(np.column_stack([same, a]), axis=0)) == len(a)
    with pytest.raises(ValueError):
        allocations(14, 1)


def test_assignment_and_loss():
    rng = np.random.default_rng(52)
    y = rng.normal(size=(30, 25, 3))
    a = aligned_targets(y, True)
    a0 = aligned_targets(y, False)
    np.testing.assert_array_equal(a[:, :75], a0)
    arm, grip = outcomes(y[:, 1:])
    total = np.square(y).mean()+.5*(np.square(arm).mean()+np.square(grip).mean())
    np.testing.assert_allclose(np.square(a).sum()/(30*75), total)


def test_only_candidate_is_present():
    p = mock_panel(24)
    base = candidate_state(p)
    p["request"] *= .5
    p["finger"] *= 0.
    np.testing.assert_array_equal(base, candidate_state(p))


def test_predictor_shapes():
    p = mock_panel()
    t = allocations(12, 731)
    for mode, n in (("sparse", 10), ("dense", 2), ("align", 4)):
        values = dict(predictors(p, p, p["request"][:, :, -1], np.ones(12), 731, t, 2, mode))
        assert len(values) == n
        assert all(v.shape == (12, 25, 3) and np.isfinite(v).all() for v in values.values())
