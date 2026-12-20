"""Test shared-forecast lower bounds and distinguish timing from endpoint success."""
import numpy as np
import pytest

from cross_bound import diameter, shared


def test_competing_predictions_and_midpoint():
    rng = np.random.default_rng(142)
    x, y, m = rng.normal(size=(3, 25, 4, 3))
    d = diameter(x, y)
    np.testing.assert_allclose(diameter(.5*(x+y), x), d/2.)
    assert (diameter(m, x)+diameter(m, y)+1.e-9 >= d).all()
    with pytest.raises(ValueError):
        diameter(x, y[:, :2])
    x[0, 2] = np.nan
    with pytest.raises(ValueError):
        diameter(x, y)


def test_displacement_can_change_with_shared_video_and_unaltered_final_status():
    p = np.zeros((2, 25, 2, 3))
    p[1, -1, 0, :2] = .003, .004
    status = np.zeros((2, 25), dtype=bool)
    status[1, -2] = True
    status[:, -1] = True
    info = {k: np.array([1, 1]) for k in ("video_seeds", "video_noise", "imagined", "latent_hash")}
    info.update(positions=p, success=status, action_seeds=[0, 1], action_noise=["x", "y"], pinch=p[:, :, 0])
    v = shared(info, 0, 1)
    assert v["any_status"] and not v["end_status"]
    assert v["endpoint"] == pytest.approx(5.) and v["path"] == pytest.approx(5./24.)
    info["video_noise"][0] = 0
    with pytest.raises(AssertionError):
        shared(info, 0, 1)
