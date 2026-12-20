"""Check the definition of video timing, the ranking statistic and layout resampling."""
from itertools import permutations
import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from reliability_capture import PIXELS, TIMES, discrepancy, pool, metrics
from reliability_early import quantities, auc, probability


def test_exact_camera_mse_and_alignment():
    a = np.zeros(PIXELS, dtype="u1")
    z = np.stack([a]*len(TIMES))
    z[:, :, :416] = 255
    y = z.copy()
    y[1, :, 416:] = 80
    obs = metrics(a, z, y, np.zeros_like(z))
    np.testing.assert_array_equal(obs["loss"][:, 0], 0.)
    np.testing.assert_array_equal(obs["loss"][:, 1], [0., 6400., 0.])
    np.testing.assert_array_equal(obs["post"][:, 0], 65025.)
    np.testing.assert_array_equal(pool(z)[:, :, :26], 255)
    np.testing.assert_array_equal(pool(z)[:, :, 26:], 0)
    with pytest.raises(ValueError):
        discrepancy(z, z[0])
    with pytest.raises(ValueError):
        discrepancy(z.astype(float), z.astype(float))


def test_task_depth_standardization():
    x = np.ones((2, 4, 3, 3, 2))
    x[:, 0] = 0
    x[:, 1] *= 3
    x[0, 2, 0] = 8
    q = quantities(x)
    for v in q.values():
        np.testing.assert_allclose(v.mean(1), 0., atol=1.e-9)
    np.testing.assert_array_equal(q["both"], q["exterior"])
    assert q["both"][1, 1] > q["both"][1, 2] > q["both"][1, 0]


def test_paired_auc_against_direct_replication():
    s = np.array([[1, 1, 2, 3], [4, 3, 1, 2]])
    fail = np.array([[0, 1, 0, 1], [1, 1, 0, 0]], bool)
    weights = np.array([[1]*4, [2, 1, 0, 1], [0, 1, 3, 2], [4, 0, 0, 0]])
    estimated = auc(s, fail, weights)
    for row, x in zip(estimated, weights, strict=True):
        for j in range(2):
            y = np.repeat(fail[j], x)
            if y.min() == y.max():
                assert np.isnan(row[j])
            else:
                assert row[j] == pytest.approx(roc_auc_score(y, np.repeat(s[j], x)))
    draws = np.array(list(permutations(np.arange(4))))
    a, p = probability(s, fail, draws)
    assert a == pytest.approx(estimated[0].mean())
    direct = np.array([np.mean([roc_auc_score(fail[i, d], s[i]) for i in range(2)]) for d in draws])
    assert p == pytest.approx((1+(np.abs(direct-.5) >= abs(a-.5)).sum())/25.)
    with pytest.raises(ValueError):
        probability(s, np.ones_like(fail), draws)


def test_balanced_rank_null():
    fail = np.array([[0, 1, 1, 0]], bool)
    obs = auc(np.ones((1, 4)), fail, np.ones((1, 4)))
    assert obs.item() == pytest.approx(.5)
    with pytest.raises(ValueError):
        auc(np.zeros_like(fail), fail.astype(float), np.ones((1, 4)))
