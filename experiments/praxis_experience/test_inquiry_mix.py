"""Keep a matched forced schedule and resample both sources of variation."""
import numpy as np

from inquiry_mix import SEEDS, NAMES, actions, crossed_interval, stats
from inquiry_diversity import NEW
from test_continuation_learning import mock_panel


def test_forced_rows_and_permutations():
    p = mock_panel(48)
    t = np.repeat(["task1", "task2"], 24)
    s = np.tile(np.repeat([1, 2, 3, 4], 6), 2)
    choices, free = actions(p, t, s, lambda i, j: np.zeros(3), 765)
    forced = np.setdiff1d(np.arange(48), free)
    assert len(free) == len(forced) == 24
    assert set(choices) == set(NAMES)
    for k in set(NAMES)-{"alternate", "uniform"}:
        np.testing.assert_array_equal(choices[k][forced], choices["video"][forced])
    for task in np.unique(t):
        ix = free[t[free] == task]
        np.testing.assert_array_equal(np.sort(choices["video"][ix]), np.sort(choices["permuted"][ix]))
    assert not set(SEEDS).intersection(NEW)


def test_crossed_scores_resample_common_effects():
    rng = np.random.default_rng(4128)
    delta = rng.normal(size=(12, 4, 3))
    delta[..., 1] = .75
    result = crossed_interval(delta, repetitions=1000)
    np.testing.assert_allclose(result[1], [.75, .75])
    assert result[0, 0] < delta[..., 0].mean() < result[0, 1]
    assert np.all(result[:, 0] <= result[:, 1])
