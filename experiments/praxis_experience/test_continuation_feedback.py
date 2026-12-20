"""Verify what the two corrections can change."""
import numpy as np
import pytest

from continuation_feedback import GAINS, forecast, inverse_projection, observation, select
from continuation_data import project
from continuation_learning import rules
from test_continuation_learning import mock_panel


def test_feedback_controls():
    p = mock_panel()
    b = rules(p)["gated"]
    s = observation(p)
    np.testing.assert_array_equal(forecast(b, s, "praxis", "slope", 0.), b)
    d = forecast(b, s, "praxis", "offset", .5)
    assert np.any(abs(d-b) > .01)
    np.testing.assert_allclose(d-d[:, :1], b-b[:, :1], atol=1.e-9)
    p["dream"].fill(0.)
    np.testing.assert_array_equal(forecast(b, observation(p), "praxis", "offset", .5), b)
    assert np.isfinite(forecast(b, s, "kinematic", "slope", .75)).all()


def test_response_to_sliding_and_visibility():
    p = mock_panel()
    p["cmd"][:, :9, 12] = .8
    p["pinch"][:, :, 0] += np.linspace(0., .075, 10)
    b = rules(p)["gated"]
    s = observation(p)
    # The observed object is stationary while the fingers are moving.
    updated = forecast(b, s, "kinematic", "slope", 1.)
    assert np.linalg.norm(updated) < .1*np.linalg.norm(b)
    np.testing.assert_array_equal(updated[:, 13:19], 0.)
    p["now"].fill(0.)
    p["past"].fill(0.)
    np.testing.assert_array_equal(forecast(b, observation(p), "kinematic", "slope", 1.), b)


def test_visible_projection_and_gain_split():
    p = mock_panel()
    x = p["pinch"][:, -1]
    e = np.full((len(x), 2), .01)
    d = np.einsum("bij,bj->bi", inverse_projection(x), e)
    np.testing.assert_allclose(project(x+d/1000.)-project(x), e, atol=2.e-6)
    with pytest.raises(ValueError):
        select(dict(p, split=np.repeat("eval", len(x))))
    p.update(split=np.repeat("pilot", len(x)), task=np.repeat("a", len(x)), scene=np.arange(len(x)),
             nominal=rules(p)["gated"][:, 0])
    assert all(v["gain"] == 0. for v in select(p).values())
