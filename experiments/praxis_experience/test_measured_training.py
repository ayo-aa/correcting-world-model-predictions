"""Recover only the selected sensor reading. Preserve losses of visibility."""
import numpy as np
import pytest

from measured_training import observations, partial


def test_choose_once_before_observing_motion():
    train = dict(split=np.repeat("train", 6), scene=np.arange(6), request=np.zeros((6, 4, 12, 3)))
    a = np.array([2, 1, 0, 2, 3, 1])
    data = np.full((6, 4, 3), np.nan)
    data[np.arange(6), a] = np.arange(6)[:, None]
    data[3, 2] = np.nan
    valid = np.ones((6, 4), bool)
    valid[3, 2] = False
    camera = dict(ok=valid, motion=data)
    rows, act, y = observations(train, camera, a)
    np.testing.assert_array_equal(rows, [0, 1, 2, 4, 5])
    np.testing.assert_array_equal(act, a[rows])
    np.testing.assert_array_equal(y[:, 0], rows)
    y[:] = 0.
    assert data[-1, 1, 0] == 5.
    for bad in (a-1, a+1, a.astype(float), a[:-1], a[:, None]):
        with pytest.raises(ValueError):
            observations(train, camera, bad)
    with pytest.raises(ValueError):
        observations(dict(train, split=np.repeat("eval", 6)), camera, a)
    with pytest.raises(ValueError):
        observations(train, dict(camera, ok=np.ones_like(valid)), a)
    with pytest.raises(ValueError):
        observations(train, dict(camera, ok=np.zeros_like(valid)), a)


def test_subset_requires_every_preselected_layout():
    q = dict(task=np.repeat(["peg_in_hole_6mm", "stack_three_blocks"], 18),
             scene=np.tile(np.arange(2100, 2118), 2), split=np.repeat("train", 36))
    np.testing.assert_array_equal(np.flatnonzero(partial(q)), np.arange(16))
    q["split"][3] = "eval"
    with pytest.raises(ValueError):
        partial(q)
