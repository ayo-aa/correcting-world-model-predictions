"""Check information selection against explicit covariance updates."""
import numpy as np
import pytest

from continuation_inquiry import (basis, choose, episodes, fixed, NOISE, response,
                                  STRATEGIES, update, values)
from continuation_learning import K, rows_for
from inquiry_score import evaluate
from response_score import outcomes
from test_continuation_learning import mock_panel


def test_variance_gain_matches_explicit_posterior():
    p = mock_panel()
    phi, bias, arm = [x[0] for x in basis(p)]
    rng = np.random.default_rng(1812)
    mean = rng.normal(size=phi.shape[1])
    covariance = np.eye(len(mean))
    pred, k, v = response(phi, bias, arm, mean, covariance)
    wc, var = values(arm, v)
    for j in [1, 5, 8, 16, 19, 22]:
        after, new = update(mean, covariance, arm[j], pred[j], k[j], var[j], pred[j])
        np.testing.assert_array_equal(after, mean)
        grad = k[:, :, None]*arm[:, None]
        a, g = outcomes(grad[1:].transpose(1, 0, 2))
        def risk(c):
            return .5*sum(np.einsum("id,ij,jd->", t.reshape(len(mean), -1), c,
                                    t.reshape(len(mean), -1))/(t[0].size/3) for t in [a, g])
        np.testing.assert_allclose(wc[j], risk(covariance)-risk(new), atol=1.e-8)
        assert np.linalg.eigvalsh(new).min() >= 0.


def test_expected_does_not_see_outcomes_and_adaptive_has_one_read():
    p = mock_panel()
    b = basis(p)
    order = np.arange(12)
    def denied(*args):
        raise AssertionError("Outcome read")
    e = choose(b, order, "expected", denied)
    seen = []
    def record(i, j):
        assert i == len(seen) and 1 <= j < K
        seen.append(j)
        return np.zeros(3)
    a = choose(b, order, "contrast", record)
    np.testing.assert_array_equal(seen, a)
    assert e[0] == a[0]
    _, _, arm = b
    mean = np.zeros(b[0].shape[-1])
    covariance = np.eye(len(mean))
    with pytest.raises(ValueError):
        update(mean, covariance, arm[0, 1], np.zeros(3), mean, 0., np.full(3, np.nan))


def test_order_and_draws():
    n = 48
    p = mock_panel(n)
    tasks = np.repeat(["A", "B"], n//2)
    scenes = np.tile(np.repeat(np.arange(4), 6), 2)
    order, cut = episodes(tasks, scenes, 921)
    np.testing.assert_array_equal(cut, np.arange(1, 9)*6)
    assert np.sum(tasks[order[:12]] == "A") == 6
    q = fixed(p, order, 921)
    np.testing.assert_array_equal(q["random"], rows_for(n, "one", 921)[1])
    np.testing.assert_array_equal(np.bincount(q["balanced"])[1:], 2)


def test_miniature_acquisition(tmp_path):
    p = mock_panel()
    p.update(task=np.repeat(["pickup", "stack"], 6), scene=np.tile([1, 1, 2, 2, 3, 3], 2),
             split=np.repeat("train", 12), call=np.tile([0, 1], 6), cell=np.zeros(12, int),
             displacement=p["request"][:, :, -1], flags=np.zeros((12, 25, 4), bool))
    t = dict(p, scene=p["scene"]+3, split=np.repeat("eval", 12))
    stats = evaluate(p, t, tmp_path, stages=(2, 6), seeds=(81,), trees=2)
    assert all(name+"_6" in stats["effect"] for name in STRATEGIES)
    assert np.isfinite(stats["effect"]["expected__minus__contrast_6"]["mean"])
