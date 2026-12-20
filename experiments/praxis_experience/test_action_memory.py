"""Unit tests for cross-task physical response and choice."""
import os
from pathlib import Path
import numpy as np
import pytest

from action_memory import build, coefficients, policies
from memory_menu import goals, costs
from memory_distribution import outcome_cost
from memory_decisions import DIR, distribute


def test_matrix_and_even_term():
    rng = np.random.default_rng(71)
    right = rng.normal(size=(4, 8, 3, 3))
    even = rng.normal(size=right.shape)
    step = np.broadcast_to(12.*DIR[None, None], (4, 8, 6, 3))
    y = np.einsum("nkai,nkij->nkaj", step, right)+np.repeat(even, 2, axis=2)
    slopes, intercepts = coefficients(y, step)
    np.testing.assert_allclose(slopes, right)
    np.testing.assert_allclose(intercepts, even)
    out = build(step[:, 0], slopes, intercepts, np.zeros((4, 12)))
    np.testing.assert_allclose(out["quadratic"], y)
    w = policies(out | {"nominal": step[:, :1]}, "direction")
    np.testing.assert_array_equal(w["matrix"], w["matrix_risk"])


def test_rigid_and_free_have_same_expected_cost_ranking():
    x = np.array([[[6., 0., 0.], [12., 0., 0.]]])
    target = np.array([[6., 0., 0.]])
    s = np.array([[0., 1.]])
    np.testing.assert_allclose(costs(x*s.mean(), target), [[[3., 0.]]])
    np.testing.assert_allclose(outcome_cost(x, s, target), [[[3., 6.]]])
    np.testing.assert_array_equal(distribute(outcome_cost(x, s, target)), distribute(costs(x, target)))


def test_random_directions_have_exact_opposites():
    t = goals()["sphere"]
    a, b = np.split(t, 2)
    np.testing.assert_array_equal(a, -b)
    d = np.linalg.norm(t, axis=1)
    assert np.all((d > 3.) & (d < 21.)) and not np.isin(d, [6., 12., 18.]).any()
    np.testing.assert_array_equal(t, goals()["sphere"])


def test_risk_keeps_deterministic_outcomes():
    rng = np.random.default_rng(411)
    x = rng.normal(size=(14, 26, 3))
    t = goals()["sphere"]
    s = np.ones((14, 8))*.7
    np.testing.assert_allclose(costs(.7*x, t), outcome_cost(x, s, t), atol=1.e-7)


@pytest.mark.skipif("PRAXIS_RECORDINGS" not in os.environ, reason="Needs the archived branch experiment")
def test_no_target_outcomes_used_for_memory_response():
    from arm_data import prepare
    from episodic_memory import make_prior
    from tracker_analysis import read_points
    from action_memory import responses
    root = Path(os.environ["PRAXIS_RECORDINGS"])
    t = prepare(root, 12)
    a, b = read_points(t.p, root/"colors")
    prior = make_prior(t.p, t.mask, a, b)
    with np.load(root/"retrieval-controls"/"point-eval.npz") as z:
        bank = {k: z[k] for k in z.files}
    pred, _ = responses(t, bank, prior, "current")
    t.y[bank["rows"]] = np.nan
    t.trial.support[bank["rows"]] = np.nan
    # The two timing alternatives should also be invisible at all source trials.
    t.y[:, :, 6:] = np.nan
    after, _ = responses(t, bank, prior, "current")
    for key, row in pred.items():
        np.testing.assert_array_equal(row, after[key])
