"""Check that each counterfactual changes only the intended factor."""
import numpy as np
import pytest

import isolate_grip as crossing
import isolate_score as score
import gentle_motion as small
import partial_execution as full


def test_common_arm_and_grip_and_unchanged_replay(tmp_path):
    cmd = np.random.default_rng(13).uniform(size=(12, 13)).astype("f4")
    cmd[[0, 1], 12] = 0., 1.
    for generator in (full.schedule_after, small.schedule, crossing.schedule):
        pose, grip = generator(cmd)
        np.testing.assert_array_equal(pose[0], cmd[:, :12])
        np.testing.assert_array_equal(grip[0], cmd[:, 12])
    a, f = full.schedule_after(cmd)
    b, g = small.schedule(cmd)
    cross = crossing.schedule(cmd)
    for k in (1, 7):
        np.testing.assert_array_equal(cross[0][k:k+6], b[1:7])
        np.testing.assert_array_equal(cross[1][k:k+6], f[k+12:k+18])
        np.testing.assert_array_equal(cross[0][k+12:k+18], a[1:7])
        np.testing.assert_array_equal(cross[1][k+12:k+18], g[k+6:k+12])
    assert crossing.freeze(tmp_path) == crossing.freeze(tmp_path)


def test_effect_contrasts_and_grip_index():
    full_grid = np.zeros((1, 25, 3))
    small_grid = np.zeros((1, 23, 3))
    control_grid = np.zeros_like(full_grid)
    for a, start, end, gap in ((full_grid, 19, 25, 18), (small_grid, 13, 19, 3),
                               (control_grid, 7, 13, 12), (control_grid, 19, 25, 2)):
        a[:, start:end, 2] = gap
    y = score.panel(full_grid, small_grid, control_grid)
    result = dict(zip(score.NAMES, score.effects(y, np.zeros_like(y))[0], strict=True))
    assert result["grip_full12"] == 18 and result["grip_small6"] == 3
    assert result["grip_arm_distance_full"] == 6
    assert result["grip_arm_distance_small"] == -1
    assert result["grip_interaction"] == 7
    assert result["arm_full6"] == result["arm_small12"] == 0.
    assert result["effect_small12"] == 1.
    assert result["scale_grip_range_6"] == 9.
    z = y.copy()
    z[:, :, :, ::2, 0] += 4.
    observed = score.effects(y, z)
    np.testing.assert_array_equal(observed[0, :9], 0.)
    np.testing.assert_array_equal(observed[0, 9:13], 4.)
    with pytest.raises(ValueError):
        score.effects(y[:, :-1], z)
