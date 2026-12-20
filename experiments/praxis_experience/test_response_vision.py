"""Validate pixel tracking, sensor substitution and hidden-outcome isolation."""
import numpy as np
import pytest

import response_data as d
import response_memory as m
from response_pixels import inspect_frames, jacobian, paths, regions, project
from response_vision import estimate, response
from response_information import choose
from test_response import example


def test_initial_selection_occlusion_and_disappearance():
    imgs = np.zeros((2, 1+2*d.Q, 224, 416, 3), dtype=np.uint8)
    imgs[0, :, 10:17, 120:132, 1] = 160
    imgs[0, 0, 75:79, 200:206, 2] = 255
    imgs[0, 1:, 72:76, 201:207, 2] = 255
    imgs[0, 1:, 20:22, 50:52, 2] = 208
    imgs[0, 3, 70:80, :, 2] = 0
    # Color appearing for the first time at a later tick cannot define the object.
    imgs[1, 4:, :, :, :] = imgs[0, 4:]
    r = inspect_frames(np.array([[[202., 74.]], [[202., 74.]]]), imgs)
    np.testing.assert_array_equal(r["color"], ["blue", ""])
    np.testing.assert_array_equal(r["initially"], [True, False])
    assert not r["seen"][0, 1, 0] and not r["seen"][1].any()
    np.testing.assert_array_equal(r["motion"][0, 0, 1], [1., -3.])
    np.testing.assert_array_equal(r["motion"][1], 0.)
    with pytest.raises(ValueError):
        regions(imgs[0, 0].astype(float))


def test_projection_units_and_sign():
    x = example(2, np.random.default_rng(17), 4)
    y = paths(x)
    origin = np.stack([d.hand_position(p) for p in x["palm"]])
    np.testing.assert_allclose(y[:, 0], project(origin))
    delta = np.array([[1., -2., 1.], [-2., 1., 0.]])
    real = project(origin+delta/1000.)-y[:, 0]
    np.testing.assert_allclose(np.einsum("bij,bj->bi", jacobian(x), delta), real, atol=.004)


@pytest.mark.parametrize("mode", ["screen", "camera", "wide", "tight", "opposite"])
def test_no_hidden_access(mode):
    rng = np.random.default_rng(1213)
    n = 9
    train, test = example(33, rng, 50), example(n, rng, 0)
    frames = dict(seen=np.ones((n, d.Q, 2), bool), motion=rng.uniform(-5., 5., (n, d.Q, 2, 2)),
                  initially=np.ones(n, bool))
    dist = m.distances(m.inputs(test), m.inputs(train))["forecast"]
    mem, post, picks = estimate(train, test, frames, dist, mode)
    idx = picks["active"]
    keep = np.zeros((n, len(d.TRIALS)), bool)
    keep[:, 0] = True
    keep[np.arange(n), idx] = True
    test["sensor"][~keep] = 123.
    if mode == "screen":
        test["displacement"][~keep] = 123456.
    else:
        test["displacement"][:] = np.nan
    frames["motion"][~keep[:, :d.Q]] = -123.
    frames["seen"][~keep[:, :d.Q]] = False
    mem2, post2, picks2 = estimate(train, test, frames, dist, mode)
    np.testing.assert_array_equal(mem.forecast, mem2.forecast)
    for k in picks:
        np.testing.assert_array_equal(picks[k], picks2[k])
    np.testing.assert_array_equal(post[:, 0], post2[:, 0])
    np.testing.assert_array_equal(m.selected(post, idx), m.selected(post2, idx))
    with pytest.raises(ValueError):
        response(test, frames, jacobian(test), np.full(n, d.Q), 2.5, mode)


def test_grip_fallback():
    u = np.random.default_rng(26)
    train, test = example(27, u, 50), example(6, u, 0)
    frames = dict(seen=np.zeros((6, d.Q, 2), bool), motion=u.normal(size=(6, d.Q, 2, 2)),
                  initially=np.ones(6, bool))
    dist = m.distances(m.inputs(test), m.inputs(train))["images"]
    _, w, _ = estimate(train, test, frames, dist, "camera")
    _, ref, *_ = m.infer(train, test, dist, "grip")
    np.testing.assert_array_equal(w, ref)


def test_expected_planner_cannot_read_first_measurement():
    u = np.random.default_rng(162)
    train, test = example(33, u, 40), example(14, u, 0)
    dist = m.distances(m.inputs(test), m.inputs(train))["forecast"]
    ref = choose(train, test, dist)
    test["sensor"][:, 0] = 0.
    test["displacement"][:, 0] = 0.
    for k in ("sensor", "displacement"):
        test[k][:, 1:] = np.nan
    other = choose(train, test, dist)
    for s in m.SENSE:
        for label in ("before", "expected"):
            np.testing.assert_array_equal(ref[s]["policy"][label], other[s]["policy"][label])
        assert np.any(np.abs(ref[s]["posterior"]-other[s]["posterior"]) > 1.e-5)
        assert np.isfinite(other[s]["criterion"]).all()
