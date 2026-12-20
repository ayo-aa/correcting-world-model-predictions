"""Verify the paired-image statistic, the sign convention and cross fitting."""
from __future__ import annotations
import numpy as np
import pytest

from cross_score import image_scores, moments, conditional_scores, kernel, pool, report, COLUMNS


def test_pairing_can_be_good_while_pixel_error_grows():
    g = np.full((4, 224, 832, 3), 6., dtype=np.float32)
    y = np.ones_like(g)
    y[:, :, 416:] *= -1.
    z = moments(g, y)
    assert z.shape == (4, 2, 4)
    a = image_scores(z.sum(0))
    np.testing.assert_array_equal(a[:, 3], [1., 0.])
    np.testing.assert_array_equal(a[:, 4], [1., -1.])
    np.testing.assert_array_equal(a[:, 5], [-24., -48.])
    assert image_scores(z.sum((0, 1)))[3] == .5
    p = pool(y)
    assert p.shape == (4, 14, 52, 3)
    np.testing.assert_array_equal(p[:, :, :26], 1.)
    np.testing.assert_array_equal(p[:, :, 26:], -1.)


def test_scores_aggregate_each_pair_then_each_call():
    x = np.zeros((3, 5, 2, 4, 2, 4))
    x[..., 3] = 1.
    x[:, 0, 0, :, 0, :3] = [4., 1., 2.]
    d = dict(task=np.array(["a", "a", "b"]), ik=np.zeros(3), bad=np.zeros(3), job=[7]*3,
             physical=np.zeros((3, 5, len(COLUMNS))), moments=x)
    u = report(d, False)
    assert u["video"]["pre"]["exterior"]["paired_credit"]["calls"] == .75
    assert u["video"]["pre"]["wrist"]["paired_credit"]["calls"] == .5
    assert u["action"]["pre"]["both"]["paired_credit"]["calls"] == .5
    assert u["repeat"]["post"]["both"]["comparisons"] == 3


def test_conditioned_scale_and_held_out_indices():
    rng = np.random.default_rng(221)
    task = np.repeat(np.arange(4), 6)
    seed = np.tile(np.repeat(np.arange(3), 2), 4)
    x = rng.normal(size=(len(task), 4))
    k = x@x.T
    v = rng.normal(size=(len(task), 36))
    y = v*.12
    def fit(a):
        return conditional_scores(k, v, a, task, seed, .3)
    res = fit(y)
    np.testing.assert_allclose(res["scale"], .12, atol=1.e-10)
    np.testing.assert_allclose(res["plus_video"], 0., atol=1.e-10)
    assert min(res["matched"]) > 0.
    altered = y.copy()
    altered[(task == 0) | (seed == 0)] += 4.
    r = fit(altered)
    np.testing.assert_allclose(res["scale"][:2], r["scale"][:2], atol=1.e-10)
    with pytest.raises(ValueError):
        conditional_scores(k, v, y, task, np.zeros(len(y)), .3)


def test_kernel_accepts_reversals():
    rng = np.random.default_rng(49)
    a, b = rng.normal(size=(2, 9, 24, 13))
    img = rng.normal(size=(9, 40))
    k = kernel(a, b, img)
    sign = np.where(np.arange(9) < 5, 1., -1.)
    c, d = a.copy(), b.copy()
    c[5:], d[5:] = b[5:], a[5:]
    np.testing.assert_allclose(k*sign[:, None]*sign, kernel(c, d, img))
    assert np.linalg.eigvalsh(k).min() >= -1.e-6


def test_direct_regression_matches_gram_solution():
    rng = np.random.default_rng(142)
    x = rng.normal(size=(24, 3))
    v = rng.normal(size=(24, 5))
    y = rng.normal(size=(24, 5))
    task = np.repeat(np.arange(4), 6)
    seed = np.tile(np.repeat(np.arange(3), 2), 4)
    k = x@x.T
    res = conditional_scores(k, v, y, task, seed, .3)
    for i in range(len(x)):
        train = (task != task[i]) & (seed != seed[i])
        design = np.column_stack((np.kron(x[train], np.eye(5)), v[train].ravel()))
        lam = .3*np.mean(np.sum(x[train]**2, axis=1))
        penalty = np.diag([lam]*15+[0.])
        beta = np.linalg.solve(np.dot(design.T, design)+penalty, np.dot(design.T, y[train].ravel()))
        pred = x[i]@beta[:-1].reshape(3, 5)
        np.testing.assert_allclose(res["scale"][i], beta[-1], atol=1.e-10)
        for key, sign in [("plus_video", 1.), ("wrong_video", -1.)]:
            mse = np.mean((y[i]-pred-sign*beta[-1]*v[i])**2)
            np.testing.assert_allclose(res[key][i], mse, atol=1.e-10)
