"""Check both couplings with an exhaustive example and exact marginals."""
import numpy as np
import pytest

import paired_risk as risk
import spectrum_inquiry as iq
from test_measured_feedback import setup


def test_independence_changes_an_individual_event_with_identical_marginals():
    # Under rules one and two, distances drop by exactly two millimeters.
    shifts = np.zeros((1, 3, 2, 3))
    shifts[0, :, :, 0] = [[3., 13.], [1., 11.], [5., 7.]]
    p = np.array([[.3, .7]])
    prediction = risk.Forecast.build(shifts, np.zeros((1, 7, 3)))
    f = prediction.price(p)
    np.testing.assert_allclose(f.shared[0, 0], [0., 0., .3])
    np.testing.assert_allclose(f.independent[0, 0], [0., .21, .3])
    np.testing.assert_allclose(f.mean[0, 0], [10., 8., 6.4])
    for i in (1, 2):
        u = shifts[0, i, :, 0]
        base = shifts[0, 0, :, 0]
        expected = f.mean[0, 0, i]-f.mean[0, 0, 0]
        assert p[0]@(u-base) == pytest.approx(expected)
        assert p[0]@(u[:, None]-base[None, :])@p[0] == pytest.approx(expected)
    actions = f.choices()
    assert np.all(actions["best"] == 2)
    assert np.all(actions["shared"] == 1)
    assert np.all(actions["independent"] == 0)
    assert np.all(actions["veto_shared"] == 0)
    with pytest.raises(ValueError):
        prediction.price(p*.5)
    with pytest.raises(ValueError):
        f.choices(limit=1.01)


def test_no_action_change_never_harms_and_ties_prefer_original():
    y = np.ones((2, 3, 4, 3))
    y[:, :, 1] *= 40.
    f = risk.Forecast.build(y, np.zeros((2, 7, 3))).price(np.full((2, 4), .25))
    np.testing.assert_array_equal(f.independent[:, :, 0], 0.)
    for act in f.choices().values():
        np.testing.assert_array_equal(act, 0)
    actual = np.zeros_like(f.mean)
    actual[:, :, 1:] = 1.
    fields = risk.evaluate(f, actual)
    np.testing.assert_array_equal(fields["brier_shared"], 0.)
    assert np.all(fields["brier_independent"] > 0.)
    actual[:, :, 1] = 2.
    fields = risk.evaluate(f, actual)
    np.testing.assert_array_equal(fields["proposed"], 1.)
    np.testing.assert_array_equal(fields["base"], .5)


def test_blocks_agree_with_frozen_training_dynamics_and_action_order():
    z = setup(4)
    rng = np.random.default_rng(57)
    z["finger"] = rng.random(z["finger"].shape)
    z["request"] += rng.standard_normal(z["request"].shape)
    m = risk.mechanisms(z)
    np.testing.assert_array_equal(m[:, :, :5], risk.prepare(z).endpoints)
    j = rng.integers(0, m.shape[1], size=iq.COUNT)
    x = {**z, **{k: z[k][:, j] for k in ("finger", "request")}}
    np.testing.assert_array_equal(iq.mechanics(x, risk.prepare(x)), m[:, j])
    np.testing.assert_allclose(risk.evidence(np.zeros((3, len(risk.RULES), 3)), np.zeros((3, 3))),
                               risk.prior(3))
    with pytest.raises(ValueError):
        risk.mechanisms(dict(z, simulator=np.zeros(4)))


def test_learning_uses_one_measurement_per_training_state():
    n = 20
    rng = np.random.default_rng(78)
    a = np.arange(n)%2
    tr = dict(task=np.repeat(["x", "y"], n//2), scene=np.arange(n), split=np.repeat("train", n),
              request=np.zeros((n, 2, 12, 3)))
    camera = dict(ok=np.ones((n, 2), bool), motion=rng.normal(size=(n, 2, 3)))
    camera["ok"][0, 0] = False
    possible = rng.normal(size=(n, 2, len(risk.RULES), 3))
    x = rng.normal(size=(n, 10))
    p, rows = risk.learn(tr, camera, a, x, possible, x, 34, 4)
    camera["motion"][np.arange(n), 1-a] = np.nan
    camera["motion"][0, 0] = np.nan
    other, _ = risk.learn(tr, camera, a, x, possible, x, 34, 4)
    np.testing.assert_array_equal(p, other)
    np.testing.assert_array_equal(rows, np.arange(1, n))
    np.testing.assert_allclose(p.sum(1), 1.)
