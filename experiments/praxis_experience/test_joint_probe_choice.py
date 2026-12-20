"""Synthetic checks for the development-only probe choice screen."""
from pathlib import Path

import numpy as np
import pytest

import joint_probe_choice as p


def synthetic(n, k, seed=77):
    rng = np.random.default_rng(seed)
    q = np.cumsum(rng.normal(0., .005, (n, 6, 13, 7)), axis=-2)
    q[..., 0, :] = 0.
    b = rng.uniform(-.009, .009, (k, 7))
    g = rng.uniform(-.28, .45, (k, 7))
    theta = np.stack((b, g), axis=1)
    theta[0] = 0.
    y = np.zeros((n, k, 6, 13, 7))
    y[..., 1:, :] = p.predict(q[:, None], y[..., 0, :], theta[None, :, None])
    return q, y


def test_roles_and_partitions():
    with pytest.raises(ValueError, match="Only fitting"):
        p.read(Path("/unused"), "other")
    tasks = np.repeat(np.arange(6), 20)
    fit = p.contexts("fit", tasks)
    np.testing.assert_array_equal(np.sort(fit.ravel()), np.arange(120))
    assert all(len(np.unique(tasks[row])) == 5 for row in fit)
    for role in fit.T:
        np.testing.assert_array_equal(np.bincount(tasks[role]), np.full(6, 4))
    tray = p.contexts("select", np.repeat("cube_in_tray", 16))
    assert all(len(set(row)) == 5 for row in tray)
    assert all(len(set(role)) == 16 for role in tray.T)
    assert all((~np.isin(tray, row).any(axis=1)).sum() == 4 for row in tray)


def test_pooled_and_axes():
    q, y = synthetic(5, 3)
    a, b = np.broadcast_to(q[:2, None], (2, 3, 6, 13, 7))
    one, both = p.pooled(a, y[0], b, y[1], nodes=48)
    exact = p.evidence.novel(a[:, 4], y[0, :, 4], noise=p.SIGMA, nodes=48, altered=False)[0]
    np.testing.assert_allclose(one[:, 4], exact, atol=1.e-12)
    exact = p.evidence.infer(a[:, 4], y[0, :, 4], b[:, 1], y[1, :, 1],
                             noise=p.SIGMA, nodes=48, altered=False)[0]
    np.testing.assert_allclose(both[:, 4, 1], exact, atol=1.e-12)
    loss = p.losses(both, np.broadcast_to(q[2:, 0], (3, 3, 13, 7)), y[2:, :, 0].swapaxes(0, 1))
    assert loss.shape == (3, 6, 6, 3)
    target = p.predict(q[4, 0], y[4, 2, 0, 0], exact[2])
    assert loss[2, 4, 1, 2] == pytest.approx(1000*abs(target-y[4, 2, 0, 1:]).mean())


def test_future_observations_cannot_change_features_or_physical_decision():
    q, y = synthetic(5, 3)
    index = np.arange(5)[None]
    original, _ = p.score_arrays(q, y, index, 42)
    assert p.verify_physics((q, y), original, 42) < 1.e-6
    changed = y.copy()
    changed[1:, ..., 1:, :] += .003
    new, _ = p.score_arrays(q, changed, index, 42)
    for key in ("static", "feedback"):
        np.testing.assert_array_equal(original[key], new[key])
    assert not np.allclose(original["error"], new["error"])
    a = p.physical_selectors((q, y), q, index, 4, 42, False)
    b = p.physical_selectors((q, changed), q, index, 4, 42, False)
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])


def test_sensitivity_reproduces_common_start_rule():
    q, y = synthetic(5, 2)
    start = y[:, 0, 0, 0]
    estimate = np.full((5, 2, 7), .002)
    prior = p.design.choose_second(q, start, q[:, 0], theta=estimate)
    result = p.precision_choice(q[:, 0], start, q, start, estimate, q[:, 0])
    np.testing.assert_array_equal(prior, result)


def test_folds_preserve_arms_layouts_and_family():
    count = np.zeros((24, 65), int)
    for train, hold in p.folds(count.shape):
        assert not (train.any(axis=1) & hold.any(axis=1)).any()
        assert not (train.any(axis=0) & hold.any(axis=0)).any()
        if not hold[:, 0].any():
            assert [hold[:, j].any(axis=0).sum() for j in (slice(1, 17), slice(17, 33), slice(33, 65))] == [4, 4, 8]
        count += hold
    assert (count == 1).all()


def test_feedback_learns_known_decision_without_query_answers():
    shape = (24, 17, 6)
    rng = np.random.default_rng(22)
    signals = rng.integers(0, 2, size=shape)
    loss = np.broadcast_to((np.arange(6) != signals[..., None])[..., None], (*shape, 6, 3)).astype(float)
    x = dict(static=np.zeros((*shape, 1)), feedback=signals[..., None])
    data = dict(x, error=loss, repeat=loss)
    for query in (None, x):
        result = p.selectors(data, 4, query)
        correct = signals[:, 1:, 4]
        assert (correct == result["feedback"][:, 1:]).mean() > .98
        assert (correct == result["commands"][:, 1:]).mean() < .7
        assert (correct == result["shuffled"][:, 1:]).mean() < .7
        np.testing.assert_array_equal(np.sort(result["feedback"][:, 1:], axis=1),
                                      np.sort(result["shuffled"][:, 1:], axis=1))


def test_privileged_diagnostics_exclude_current_target_or_overlaps():
    index = np.array([[0, 1], [1, 2], [3, 4]])
    loss = np.ones((3, 2, 6, 3))
    loss[:, :, 0, 0] = 0.
    loss[:, :, 1, 1:] = .2
    np.testing.assert_allclose(p.held_target(loss, loss), 1.)
    fresh = np.ones((3, 2, 6))
    fresh[:2, :, 0] = 0.
    fresh[2, :, 1] = 0.
    decision = p.same_arm_oracle(index, fresh)
    np.testing.assert_array_equal(decision, [[1, 1], [1, 1], [0, 0]])


def test_paired_weights_and_gain_direction():
    w = p.bootstrap(16)
    for group in np.split(w, [4, 8], axis=1):
        np.testing.assert_allclose(group.sum(axis=1), group.shape[1]/16)
    reference = np.ones((4, 17))
    candidate = reference-.125
    candidate[:, 0] = 1.25
    result = p.comparison(reference, candidate, w)
    assert result["gain_mrad"] == .125
    assert result["ordinary_gain_mrad"] == -.25
    assert result["ci95_mrad"] == [.125, .125]
    assert result["changed_win_fraction"] == result["bootstrap_positive"] == 1.
