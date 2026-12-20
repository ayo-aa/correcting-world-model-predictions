"""Independent checks for the cross-task memory study."""
from pathlib import Path
import os

import numpy as np
import pytest

from episodic_memory import distance, first_per_episode, fit_coefficient, infer
from native_panel import load_data
from tracker_analysis import read_points


def test_track_saturation_missing_points_and_alignment():
    v = np.ones((4, 2, 2))
    valid = np.array([[True, True], [True, False], [False, False], [True, True]])
    u = v*np.array([2., .25, 2., -1.])[:, None, None]
    np.testing.assert_allclose(fit_coefficient(u, v, valid), [1., .2, 0., 0.])
    with pytest.raises(ValueError):
        fit_coefficient(u[:2], v, valid)


def test_duplicate_episode_cannot_take_multiple_places():
    d = np.array([[1., 0., 3., 1., 5., 6.], [2., 3., 8., 5., 1., 9.]])
    groups = np.array([1, 1, 2, 1, 3, 3])
    np.testing.assert_array_equal(first_per_episode(d, groups, 3), [[1, 2, 4], [4, 0, 2]])
    with pytest.raises(ValueError):
        first_per_episode(d, groups, 4)


def test_extra_queries_leave_distance_unchanged():
    x = np.array([[0.], [1.], [3.]])
    y = np.array([[.1], [.2]])
    np.testing.assert_array_equal(distance(x, y), distance(x, np.r_[y, [[800.]]])[:2])


@pytest.mark.skipif("PRAXIS_RECORDINGS" not in os.environ, reason="Needs the recorded H100 trial bank")
def test_guesses_survive_destroying_all_current_outcomes():
    root = Path(os.environ["PRAXIS_RECORDINGS"])
    p = load_data(root/"audit")
    obs, pred = read_points(p, root/"colors")
    m = np.tile([False, False, True], (len(p.group), 1))
    m[p.task == "stack_three_blocks"] = True
    rows, _, values, choices, _ = infer(p, m, obs, pred, "eval")
    # Destroy information in every target observation after its initial frame.
    target = p.split == "eval"
    p["hand"][target] = np.nan
    p["objects"][target] = np.nan
    p["object0"][:] = np.nan
    p["observed"][target] = 255
    obs[target, 1:] = np.nan
    a, _, b, c, _ = infer(p, m, obs, pred, "eval")
    np.testing.assert_array_equal(a, rows)
    for k in choices:
        np.testing.assert_array_equal(choices[k], c[k])
    for n in values:
        for k in values[n]:
            np.testing.assert_array_equal(values[n][k], b[n][k])
    # Ensure the source values remain relevant as a positive control.
    obs[p.split == "train", 1:, :, :, :, 1:3] = obs[p.split == "train", :1, :, :, :, 1:3]
    _, _, zero, _, _ = infer(p, m, obs, pred, "eval")
    assert np.any(values[8]["geometry_video"] > 0.)
    np.testing.assert_array_equal(zero[8]["geometry_video"], 0.)
