"""Check signed matched experiments and preservation of the original action."""
import numpy as np
import pytest
import gentle_score as score


def test_only_signed_contrasts():
    gap = np.zeros((2, 23, 3))
    gap[0, 7:13, 0] = -2.
    gap[0, 13:19, 0] = 2.
    gap[1, 1:19:2, 1] = .75
    gap[1, 2:19:2, 1] = -.75
    gap[1, 22, 2] = -8.
    gap[:, 19, 1] = -9.
    a = score.contrasts(gap)
    np.testing.assert_allclose(a[:, :5], [[0., 4., 2., 9., 0.], [1.5, 0., .75, 9., 8.]])
    np.testing.assert_allclose(score.contrasts(gap+12.)[:, :5], a[:, :5])
    with pytest.raises(ValueError):
        score.contrasts(gap[:, :21])


def test_choosing_to_leave_the_action_unchanged():
    real = np.zeros((2, 7, 23))
    real[0, :, 1] = 4.
    real[1, :, 0] = 5.
    pref = np.ones_like(real)*6.
    row = score.decision(real, pref)
    same = dict(zip(score.GOALS, row.T, strict=True))
    np.testing.assert_array_equal(same["gain"], 0.)
    np.testing.assert_array_equal(same["change"], 0.)
    pref[0, :, 1] = 4.
    pref[1, :, 1] = 3.
    t = dict(zip(score.GOALS, score.decision(real, pref).T, strict=True))
    np.testing.assert_array_equal(t["worse"], [1., 0.])
    np.testing.assert_array_equal(t["better"], [0., 1.])
    np.testing.assert_array_equal(t["gain"], [-4., 5.])
    np.testing.assert_array_equal(t["cautious_gain"], [0., 5.])
    np.testing.assert_allclose(t["decision"]+t["gain"], t["opportunity"])
    np.testing.assert_allclose(t["cautious"]+t["cautious_gain"], t["opportunity"])


def test_metric_order_and_identity():
    rng = np.random.default_rng(928)
    y = rng.normal(size=(9, 23, 3))
    goals = {k: rng.normal(size=(9, 7, 3)) for k in ("original", "independent")}
    z = score.assess({"displacement": y}, y, goals)
    assert z.shape == (len(y), len(score.NAMES))
    for name in (*score.MEASURE, "decision", "worse", "other_decision", "other_worse"):
        np.testing.assert_array_equal(z[:, score.NAMES.index(name)], 0.)
