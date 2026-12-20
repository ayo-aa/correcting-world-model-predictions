"""Verify the value calculation, information boundary and matched schedules."""
import numpy as np
import pytest

import spectrum_inquiry as iq
from test_measured_feedback import setup


def cases(n):
    a = setup(n)
    for k in ("finger", "request"):
        a[k] = a[k][:, :iq.COUNT].copy()
    a["finger"][:] = np.linspace(0., 1., iq.COUNT)[None, :, None]
    a["finger"][:, 8:] = .1
    return a


def test_expected_contrast_reduction_scalar_and_vector():
    values = np.zeros((iq.COUNT, 2, 3))
    weights = np.array([.5, .5])
    values[2, :, 0] = [10., -10.]
    values[4, :, 1] = [3., -3.]
    gain, variance = iq.values(values, weights, 2.)
    assert variance[2] == 100. and variance[4] == 9.
    assert gain[2] == pytest.approx(109.*100./104./4.)
    assert gain[4] == pytest.approx(109.*9./13./4.)
    assert gain[3] == 0.
    assert np.all(gain >= 0.) and np.all(gain <= 109./4.)
    values[3] = values[2]
    values[5] = values[4]
    gain, variance = iq.values(values, weights, 2.)
    assert variance.max() > 0.
    np.testing.assert_array_equal(gain, 0.)
    with pytest.raises(ValueError):
        iq.values(values, weights, 0.)


def test_online_selection_uses_only_revealed_measurements():
    n = 24
    p = cases(n)
    b = iq.Library.create(p)
    rows = np.random.default_rng(27).permutation(n)
    _, mandatory = iq.schedule(p, rows, 30)
    assert (mandatory > 0).sum() == n//2
    records = []
    def read(i, a):
        assert rows[len(records)] == i
        records.append((i, a))
        return None if i == 12 else np.array([i, 5., 6.])
    one = iq.simulate(b, rows, mandatory, read, 3, "video")
    assert len(records) == n
    np.testing.assert_array_equal(one[rows], [v[1] for v in records])
    def altered(i, a):
        if i in rows[:11]:
            return None if i == 12 else np.array([i, 5., 6.])
        return np.array([-300., i, 0.])
    other = iq.simulate(b, rows, mandatory, altered, 3, "video")
    np.testing.assert_array_equal(one[rows[:12]], other[rows[:12]])
    prior = iq.simulate(b, rows, mandatory, lambda i, a: None, 3, "prior")
    matched = iq.simulate(b, rows, mandatory, altered, 3, "prior")
    np.testing.assert_array_equal(prior, matched)
    with pytest.raises(ValueError):
        iq.simulate(b, rows, mandatory, lambda i, a: np.array([np.nan, 0., 0.]), 3, "prior")


def test_history_and_imagined_video_are_separate():
    n = 32
    p = cases(n)
    q = dict(p, forecast=p["forecast"].copy())
    q["forecast"][0, 0, :, :3] = [1., 20., 21.]
    x, z = iq.Library.create(p), iq.Library.create(q)
    np.testing.assert_array_equal(x.physical, z.physical)
    np.testing.assert_array_equal(x.kernels["sense"], z.kernels["sense"])
    assert not np.array_equal(x.kernels["video"], z.kernels["video"])
    tasks = np.repeat(["a", "b"], 16)
    scenes = np.tile(np.repeat(np.arange(4), 4), 2)
    feedback = dict(ok=np.ones((n, iq.COUNT), bool), motion=x.physical[:, :, 0])
    methods, fixed, order = iq.experiment(x, p, tasks, scenes, feedback, 60)
    assert tuple(methods) == iq.STRATEGIES
    assert set(order) == set(range(n))
    for key in iq.ADAPT+iq.CONTROLS+("mix",):
        np.testing.assert_array_equal(methods[key][fixed > 0], fixed[fixed > 0])
    for key in ("a", "b"):
        subset = tasks == key
        np.testing.assert_array_equal(np.sort(methods["shuffle"][subset]), np.sort(methods["video"][subset]))
    with pytest.raises(ValueError):
        iq.Library.create(dict(p, outcomes=np.zeros(n)))
