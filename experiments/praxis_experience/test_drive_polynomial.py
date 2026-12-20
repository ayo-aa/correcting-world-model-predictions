"""Causal input and paired evaluation checks for the exploratory baseline."""
import numpy as np
import pytest

import drive_polynomial as p


def inputs(n=4):
    rng = np.random.default_rng(52)
    past = rng.uniform(size=(n, 6, 13))
    before = np.zeros((n, 7, 11))
    before[..., 6] = p.sensor.OFFSET
    before[:, -1, 3] = rng.uniform(size=n)
    request = rng.uniform(size=(n, 5, 12, 13))
    request[..., 3:12] = np.eye(3).ravel()
    return p.sensor.Proposals(past, before, request)


@pytest.mark.parametrize("family,lag", p.GRID)
def test_features_use_only_available_history(family, lag):
    u = np.arange(12)/12
    first = p.design(u, np.array(.5), family, lag)
    u[9:] = 0.
    second = p.design(u, np.array(.5), family, lag)
    np.testing.assert_array_equal(first[:9], second[:9])
    np.testing.assert_array_equal(first[0, :lag+1], np.r_[1., [.5]*(lag-1), 0.])
    np.testing.assert_array_equal(first[lag-1, 1:lag+1], np.arange(lag)/12)
    if family != "linear":
        np.testing.assert_allclose(first[lag-1, lag+1:2*lag], 1/12)
    if family == "quadratic":
        row = first[-1, 1:2*lag]
        np.testing.assert_array_equal(first[-1, 2*lag:], np.outer(row, row)[np.triu_indices(len(row))])
        if lag == 7:
            assert first.shape == (12, 105)


def test_fit_ordinary_only_and_linear_equivalence():
    x = inputs()
    y = np.zeros((4,5,12,4))
    y[...,3] = x.request[..., 12]**2
    with pytest.raises(ValueError, match="ordinary"):
        p.fit(x, y[:, None], "quadratic", 7)
    a = p.fit(x, y, "linear", 12)
    b = p.sensor.static_fit(x, y)
    bank = p.predict(x, a)
    ref = p.sensor.linear_features(*p.sensor.inputs(x)) @ b["lag"]
    np.testing.assert_allclose(bank[..., 3], np.tile(ref.clip(0.,1.),(1,3,1,1)), atol=1e-10)
    # Changing data that never enters the closure targets leaves the fit identical.
    y[..., :3] = 1.e6
    assert p.fit(x, y, "linear", 12) == a


def test_causal_prediction_and_separate_delay_and_finger_axes():
    x = inputs()
    model = dict(family="linear", lag=3, coefficients=[0., 0., 0., 1.])
    before = p.predict(x, model)
    assert before.shape == (4,12,5,12,4)
    np.testing.assert_array_equal(before[...,3], np.tile(p.sensor.filtered(x),(1,3,1,1)))
    np.testing.assert_array_equal(before[:, 0, ..., :3], before[:, 3, ..., :3])
    np.testing.assert_array_equal(before[:, 0, ..., 3], before[:, 8, ..., 3])
    x.request[:, :, 7:] = 0.
    after = p.predict(x, model)
    np.testing.assert_array_equal(before[:, :, :, :7], after[:, :, :, :7])


def test_selection_uses_declared_grid_and_fixed_tie_break():
    x, val = inputs(120), inputs(16)
    chosen, records = p.select(x, np.zeros((120,5,12,4)), val, np.zeros((16,12,5,12,4)))
    assert [(row["family"], row["lag"]) for row in records] == list(p.GRID)
    assert (chosen["family"], chosen["lag"]) == p.GRID[0]
    assert len(records) == 12 and all(row["mae_mm"] == 0 for row in records)


def test_paired_noise_and_equal_priors_reproduce_original_paths():
    rng = np.random.default_rng(8)
    y = rng.uniform(size=(24,12,5,12,4))*.004
    y[..., 3] *= 3.
    f = y.copy()
    sigma = np.ones(4)
    a = p.choices(y, f, sigma, (0,1), False)
    first, second = p.evidence.sample_scores(y, f, sigma, p.evidence.SEED+1, clean=False)
    for name, score in (("original", first[...,0,:]), ("close_open", first[...,1,:]),
                        ("fixed_pair", first[...,0,:]+second[...,1,:])):
        assert a[name][0] == p.evidence.local_accuracy(score)
        assert a[name][1].shape == (12,12,12,8,13)
        np.testing.assert_array_equal(a[name][1], p.evidence.decisions(score)["combined"])
    assert p.choices(y, f, sigma, (0,1), True)["original"][0] == 1.


def test_paired_effect_preserves_sign_and_recombination_mask(monkeypatch):
    monkeypatch.setattr(p, "DRAW_COUNT", 80)
    y = np.zeros((54,12,13))
    y[:, 5, 1] = 1
    y[:, 0, 1] = 1
    prob = np.broadcast_to(np.eye(13)[1]-np.eye(13)[0], (12,12,12,8,13))
    draws = p._draws(np.arange(54)//6)
    for label, mask in p.outcomes.assignment_masks().items():
        result = p._effect(prob, mask, y, draws)
        expected = 2/12 if label == "all" else 4/32
        assert result["mean"] == pytest.approx(expected)
        np.testing.assert_allclose(result["interval"], expected)
