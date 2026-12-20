"""Test time boundaries, anchor arithmetic and the role of the video input."""
import numpy as np
import pytest

import observed_tail as step
from carry_error import RESET_GAIN


class Constant:
    def __init__(self, value):
        self.value = value

    def predict(self, x):
        return np.full((len(x), 2), self.value, dtype=float)


def sample():
    x = np.ones((2, 3, 8))
    query = dict(start=x, geometry=x.copy(), palm=np.ones((2, 2)), hand=np.ones((2, 3, 2)),
                 grip=np.ones(2), imagined=np.ones((2, 3, 3), bool), video=np.ones((2, 3, 3, 2)))
    query["hand"][:,2] += 3.
    middle = x.copy()
    middle[...,1:3] += 7.
    fit = step.Fit(tuple(Constant(v) for v in (1., 2., 4.)), {(1,2):{}}, {(1,2):-.25})
    return query, middle, fit


def test_horizon_and_forbidden_state():
    query, frame, fit = sample()
    for i,j in ((2,2), (2,0), (-1,1)):
        with pytest.raises(ValueError):
            fit.run(query, frame, i, j)
    with pytest.raises(ValueError):
        fit.run({**query, "truth":np.ones((2,3,3))}, frame, 1, 2)
    with pytest.raises(ValueError):
        fit.run(query, frame[:,None], 1, 2)


def test_tail_differs_from_endpoint():
    query, frame, fit = sample()
    tail, end = fit.run(query, frame, 1, 2)
    np.testing.assert_allclose(tail["original"], 2.)
    np.testing.assert_allclose(tail["anchor"], 2.)
    np.testing.assert_allclose(tail["fit"], 2.-.25*5.)
    np.testing.assert_allclose(tail["arm"], 3.)
    np.testing.assert_allclose(end["original"], 4.)
    np.testing.assert_allclose(end["anchor"], 9.)
    np.testing.assert_allclose(end["reset"], 4.+RESET_GAIN*5.)
    frame[...,0] = 0.
    tail, end = fit.run(query, frame, 1, 2)
    for key in ("original", "anchor", "fit", "reset"):
        np.testing.assert_allclose(tail[key], 2.)
        np.testing.assert_allclose(end[key], 4.)


def test_real_measurement_and_video_error_are_separate():
    query, frame, fit = sample()
    expected = np.full((2, 3, 2), 2.)
    x, actual, seen, residual = step.state(query, frame, expected, 1)
    np.testing.assert_allclose(actual, 7.)
    np.testing.assert_allclose(residual, 5.)
    np.testing.assert_allclose(x["visual"][...,-2:], 6.)
    assert seen.all()
    query["video"][:,1] = 99.
    second = step.state(query, frame, expected, 1)[0]
    for k in ("direct", "observed", "error"):
        np.testing.assert_array_equal(x[k], second[k])
    np.testing.assert_allclose(second["visual"][...,-2:], -92.)
