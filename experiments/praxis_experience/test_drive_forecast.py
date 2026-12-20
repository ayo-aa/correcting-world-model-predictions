"""Synthetic checks for the physical units, decision averaging and layout pairing."""
import json
import numpy as np
import pytest

import drive_forecast as f


def decision(k):
    return np.broadcast_to(np.eye(13)[k], f.SHAPE)


def observations(n=16):
    return np.zeros((n, 12, 5, 12, 4))


def test_hand_channels_and_bit_order():
    x = np.arange(2*3*4*5*12*11).reshape(2, 3, 4, 5, 12, 11)
    y = f.opening_targets(x)
    assert y.shape == (2, 12, 5, 12, 4)
    np.testing.assert_array_equal(y[0, 7, 2, 8], x[0, 1, 3, 2, 8, [4, 5, 6, 3]])
    np.testing.assert_array_equal(y, f.opening_targets(x.reshape(2, 12, 5, 12, 11)))
    m = f.recombination()
    assert m.sum() == 32 and m.shape == (12, 8)
    assert np.flatnonzero(m[5]).tolist() == [1, 2, 5, 6]  # delay plus slow closing
    assert np.flatnonzero(m[6]).tolist() == [1, 3, 4, 6]  # delay plus slow opening
    assert np.flatnonzero(m[3]).tolist() == [2, 3, 4, 5]
    assert np.flatnonzero(m[11]).tolist() == list(range(1, 7))
    assert not m[[0, 1, 2, 4, 8]].any()


def test_distinguish_mean_trajectory_from_a_random_hypothesis():
    y = observations()
    y[..., 3] = .5
    pred = y.copy()
    pred[:, :6] += [.003, -.004, 0., .2]
    pred[:, 6:] -= [.003, -.004, 0., .2]
    probs = dict(random=(decision(0)+decision(11))*.5, robust=decision(12))
    result = f.evaluate(y, {"gru": pred}, probs, draws=80)
    assert json.loads(json.dumps(result, allow_nan=False))["cells"] == {"all": 96, "recombined": 32}
    for subset in result["scores"].values():
        methods = subset["all"]["methods"]
        for key, wanted in zip(f.METRICS, (5., 17., np.hypot(5., 17.)), strict=True):
            assert methods["random"]["error"][key]["mean"] == pytest.approx(wanted)
            assert methods["random"]["gain_over_robust"][key]["mean"] == pytest.approx(-wanted)
            assert methods["robust"]["error"][key]["mean"] == pytest.approx(0., abs=1e-12)


def test_transfer_groups_and_primary_with_common_predictor():
    y = observations()
    pred = y.copy()
    pred[..., 0] = np.array([1., 2., 3., 4., 5.])[:, None]*.001
    report = f.evaluate(y, {"gru": y, "physical": pred}, {"physical": decision(2), "joint": decision(2)},
                        primary="joint", draws=20)
    expected = dict(original=1., other=4., all=3., new_waveforms=3.5, stationary=5.,
                    unpracticed=3.25, practiced=2.)
    for group, amount in expected.items():
        record = report["scores"]["all"][group]
        contrast = record["paired"]["physical"]
        np.testing.assert_allclose(contrast["primary_gain"]["pinch_mm"]["interval"], amount)
        np.testing.assert_allclose(contrast["common_predictor_gain"]["pinch_mm"]["interval"], 0.)
        assert record["controls"]["physical"]["oracle"]["pinch_mm"]["mean"] == pytest.approx(amount)
    # A change isolated to the practiced response leaves the transfer score intact.
    pred[:, :, 1] += 100.
    again = f.evaluate(y, {"physical": pred}, {"x": decision(3)}, predictor_for={"x":"physical"}, draws=5)
    assert again["scores"]["all"]["other"]["methods"]["x"]["error"]["pinch_mm"]["mean"] == pytest.approx(4.)


def test_explicit_weighted_means_and_recombined_assignment_conditioning():
    rng = np.random.default_rng(2026)
    y = rng.uniform(size=observations(3).shape)
    p = rng.uniform(size=y.shape)
    choice = rng.integers(0, 13, size=f.SHAPE[:-1])
    prob = np.eye(13)[choice]
    tasks = ["a", "a", "b"]
    report = f.evaluate(y, {"gru": p}, {"joint": prob}, target_tasks=tasks, draws=40)
    candidates = np.concatenate([p, p.mean(1, keepdims=True)], axis=1)
    for subset, mask in (("all", np.ones((12,8), bool)), ("recombined", f.recombination())):
        expected, true = [], []
        for k, a in zip(*np.nonzero(mask), strict=True):
            picked = np.take(candidates[:, :, 0, :, 3], choice[:, :, k, a], axis=1)
            error = np.abs(y[:, None, None, k, 0, :, 3] - picked) * 85
            expected.append(np.average(error.mean((1,2,3)), weights=(.25,.25,.5)))
            actual = np.abs(y[:, k, 0, :, 3]-p[:, k, 0, :, 3])*85
            true.append(np.average(actual.mean(-1), weights=(.25,.25,.5)))
        report_row = report["scores"][subset]["original"]["methods"]["joint"]
        assert report_row["error"]["width_mm"]["mean"] == pytest.approx(np.mean(expected))
        assert report_row["excess_over_oracle"]["width_mm"]["mean"] == pytest.approx(
            np.mean(expected)-np.mean(true))


def test_layout_resampling_retains_pairing_and_source_axes():
    rng = np.random.default_rng(313)
    y = observations(4)
    p = y.copy()
    p[:, 1, :, :, 0] = np.arange(1,5)[:,None,None]*.001
    selector = (np.arange(12)[:,None] < 3) & (np.arange(12)[None,:] >= 6)
    prob = np.broadcast_to(np.eye(13)[selector.astype(int)][:,:,None,None], f.SHAPE)
    result = f.evaluate(y, {"gru": p}, {"joint": prob, "copy": prob},
                        target_tasks=["x"]*4, draws=300, seed=313)
    row = result["scores"]["all"]["all"]
    lohi = row["methods"]["joint"]["error"]["pinch_mm"]["interval"]
    # Compute the bootstrap from three independent sets of resampled counts.
    lift = rng.multinomial(12, np.full(12, 1/12), 300)/12
    tray = rng.multinomial(12, np.full(12, 1/12), 300)/12
    target = rng.multinomial(4, np.full(4, .25), 300)/4
    draws = lift[:, :3].sum(1)*tray[:, 6:].sum(1)*(target @ np.arange(1,5))
    np.testing.assert_allclose(lohi, np.quantile(draws, [.025,.975]))
    assert lohi[1] > lohi[0]
    np.testing.assert_array_equal(row["paired"]["copy"]["primary_gain"]["pinch_mm"]["interval"], [0., 0.])


@pytest.mark.parametrize("bad", ["negative", "mass", "shape", "nan", "mapping", "targets", "units"])
def test_invalid_inputs(bad):
    y = observations()
    p = y.copy()
    q = decision(0).copy()
    kwargs = {}
    if bad == "negative":
        q[..., 0] = 2
        q[..., 1] = -1
    elif bad == "mass":
        q[:] = 0.
    elif bad == "shape":
        q = q[0]
    elif bad == "nan":
        p[0] = np.nan
    elif bad == "mapping":
        kwargs["predictor_for"] = {"joint": "missing"}
    elif bad == "targets":
        y = y[:5]
    else:
        y[..., 3] = 85.
    with pytest.raises(ValueError):
        f.evaluate(y, {"gru": p}, {"joint": q}, draws=5, **kwargs)
