"""Validate the forward search and its position constraints."""
import numpy as np
import pytest

from calibration_probes import POSES, free_pose
from challenge_model import design, factors, measure, update
from transfer_moves import BASES, adjust, coefficients, evaluate, objective, optimize


def path():
    u = free_pose(*POSES[8])
    return np.concatenate((u, np.repeat(u[-1:], 6, axis=0)))


def test_inverse_position_interpolation():
    nominal = np.array([420., 55.])
    y = np.stack([nominal+50.*BASES, nominal+BASES*np.array((40., 55.))])
    targets = nominal+np.array([[0., 0.], [20., -12.], [-20., 12.]])
    adjustment, pred = optimize(y, targets)
    np.testing.assert_allclose(pred, np.stack([targets]*2), atol=.02)
    np.testing.assert_allclose(adjustment[0], targets-nominal, atol=.02)
    x, _ = optimize(y, (nominal+[200., 0.])[None])
    np.testing.assert_allclose(x[:, 0], [[50., 0.], [50., 0.]], atol=.02)


def test_all_forward_models_are_quadratic_in_shift():
    rng = np.random.default_rng(48307)
    coef = rng.normal(size=(19, 3))*.04
    initial = np.array([.36, -.03, .44])
    base = path()
    trial = design(coef, initial, adjust(base, 50.*BASES))
    hand = trial.base/1000.+rng.normal(0., .005, size=trial.base.shape)
    y = measure(trial, (0, 1, 5), hand, np.zeros((3, 24, 2)))
    state = update(factors(trial, (0, 1, 5)), y)
    samples = rng.uniform(-.6, .6, (41, 2))
    direct = design(coef, initial, adjust(base, 50.*samples))
    expected = state.predictions(direct)[:, :, -1]+direct.base[None, :, -1]
    poly = coefficients(state.predictions(trial)[:, :, -1]+trial.base[None, :, -1])
    np.testing.assert_allclose(evaluate(poly, samples), expected, atol=1.e-8)


def test_target_independence_and_command_bound():
    u = path()
    v = adjust(u, np.array([28., -18.]))
    np.testing.assert_array_equal(u[0], v[0])
    np.testing.assert_array_equal(u[:, 2:], v[:, 2:])
    np.testing.assert_allclose(1000.*(v[-1, :2]-u[-1, :2]), [28., -18.])
    with pytest.raises(ValueError):
        adjust(u, np.full(2, 50.))
    goals = objective(571, u)
    np.testing.assert_allclose(goals[0], (goals[1]+goals[2])/2.)
    assert 12.5 <= np.linalg.norm(goals[0]-goals[1]) <= 37.5
