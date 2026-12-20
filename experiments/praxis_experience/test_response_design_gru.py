"""Test boundaries for the paired arm and contact data."""
import numpy as np
import pytest

from response_design import GROUPS, GROUP, WORLDS, FIT, RECOMBINE, HISTORY, HORIZON, choices, deliver


def test_predefined_tasks_and_worlds():
    assert len(GROUP) == 18 and len(GROUPS["train"]) == 6
    assert len(GROUPS["validation"]) == 1 and len(GROUPS["stress"]) == 2
    assert not set(GROUPS["train"]) & set(GROUPS["bowl"] + GROUPS["stack"])
    for i in RECOMBINE:
        assert WORLDS[i] not in [WORLDS[j] for j in FIT]
        for k in (0, 1):
            assert WORLDS[i][k] in [WORLDS[j][k] for j in FIT]


@pytest.mark.parametrize("sign", [-1, 1])
def test_interventions_remain_separable(sign):
    x = np.random.default_rng(103).random((24, 13))
    x[:, 12] = .5
    c = choices(x, sign)
    np.testing.assert_array_equal(c[0], x[:HORIZON])
    for i in range(4):
        np.testing.assert_array_equal(c[i, 0], x[0])
    np.testing.assert_array_equal(c[0, :, :12], c[2, :, :12])
    np.testing.assert_array_equal(c[1, :, :12], c[3, :, :12])
    np.testing.assert_array_equal(c[0, :, 12], c[1, :, 12])
    np.testing.assert_array_equal(c[2, :, 12], c[3, :, 12])
    assert np.all(np.diff(c[2, :, 12]) * sign >= 0)
    np.testing.assert_allclose(c[2, -1, 12], .5 + .36 * sign)


def test_fifo_uses_executed_prefix_and_preserves_grip():
    x = np.arange((HISTORY+HORIZON)*13, dtype=float).reshape(-1, 13)
    p, c = x[:HISTORY], x[HISTORY:][None]
    for d in range(HISTORY+1):
        y = deliver(p, c, d)
        np.testing.assert_array_equal(y[0, :, :12], x[HISTORY-d:HISTORY+HORIZON-d, :12])
        np.testing.assert_array_equal(y[..., 12], c[..., 12])
    with pytest.raises(ValueError):
        deliver(p, c, HISTORY+1)

def test_changing_the_next_replan_cannot_change_any_candidate():
    x = np.random.default_rng(41).random((HORIZON*2, 13))
    before = choices(x, 1)
    x[HORIZON:] = np.nan
    np.testing.assert_array_equal(choices(x, 1), before)
    np.testing.assert_array_equal(choices(x[:HORIZON], 1), before)
