"""Exercise the information boundary for ranking Praxis candidates."""
import numpy as np
import pytest
from reliability_transfer import state_features, permitted


def test_holding_the_video_fixed():
    x = dict(call=np.full(2, 3), palm=np.zeros((2,8)), commands=np.zeros((2,18,13)),
             now=np.zeros((2,14,52,3)), guess=np.zeros((2,3,14,52,3)), movement=np.zeros((2,3,2)))
    x["palm"][:, 3] = 1.
    x["commands"][:, :, 3:12] = np.eye(3).ravel()
    x["commands"][1, 2:, 0] = .004
    data, travel = state_features(x)
    for k in ("state", "video"):
        np.testing.assert_array_equal(*data[k])
    for k in ("command", "combined"):
        assert not np.array_equal(*data[k])
    np.testing.assert_allclose(travel, [[0,0,0], [4,4,4]])
    x["commands"][1] = x["commands"][0]
    x["commands"][1, 15:, 0] = 1.
    for v in state_features(x)[0].values():
        np.testing.assert_array_equal(*v)
    x["guess"][0, 0] = 99
    f = state_features(x)[0]
    np.testing.assert_array_equal(*f["command"])
    assert not np.array_equal(*f["video"])
    x["success"] = np.arange(2)
    with pytest.raises(ValueError):
        state_features(x)
    state_features(permitted(x))
