import numpy as np
import pytest

from tempo_memory import (SUPPORT, TRAIN, HELD, PILOTS, METHODS, CELLS, STEPS, TICKS,
                          alternatives, decide, delay, forecast, estimate, LAGS)
from tempo_transfer import ACTIONS, MODELS, OUTCOMES, performance


def movement():
    # Columns 0:3 denote position, 3:12 denote orientation and 12 is grip.
    u = np.zeros((STEPS, 13))
    u[:, 0] = np.arange(STEPS)*.006
    u[:, 3:12] = np.eye(3).ravel()
    u[:, -1] = np.arange(STEPS)/STEPS
    return u


def test_held_experience_excludes_training_and_future_actions():
    assert set(SUPPORT) == set(HELD+PILOTS)
    assert not set(TRAIN) & (set(SUPPORT) | set(SUPPORT.values()))
    assert not set(SUPPORT) & set(SUPPORT.values())
    assert len(set(SUPPORT.values())) == len(SUPPORT)
    for target, past in SUPPORT.items():
        assert target.rsplit("-", 1)[0] != past.rsplit("-", 1)[0]


def test_delay_inference_excludes_gripper_and_is_causal():
    u = movement()
    v = delay(u, 2)
    np.testing.assert_array_equal(v[:, 12], u[:, 12])
    np.testing.assert_array_equal(v[2:, :12], u[:-2, :12])
    np.testing.assert_array_equal(v[:2, :12], u[[0, 0], :12])
    beta = np.zeros((3*LAGS+1, 3))
    for steps, truth in enumerate((u, v)):
        x = forecast(beta, u[0], u, steps*2)
        np.testing.assert_array_equal(x, truth[:, :3])
        chosen, _ = estimate(beta, u[0], u, x[np.array(TICKS)-1])
        assert chosen == steps*2
    rng = np.random.default_rng(940)
    b = rng.normal(size=beta.shape)
    altered = u.copy()
    altered[9:, :3] *= -2.
    for lag in (0, 2):
        np.testing.assert_array_equal(forecast(b, u[0], u, lag)[:9], forecast(b, u[0], altered, lag)[:9])
    with pytest.raises(ValueError):
        delay(u, 1)


def test_direct_timing_controls_and_null_response():
    u = movement()
    z = np.repeat(u[None], len(CELLS), axis=0)
    data = alternatives(z)
    for choice in ("advance", "delay"):
        np.testing.assert_array_equal(data[choice][[0, -1]], u[[0, -1]])
        np.testing.assert_array_equal(data[choice][:, -1], u[:, -1])
    for key in METHODS:
        for lag in (0, 2):
            assert decide(key, lag) in ACTIONS
            if lag == 0 and not key.startswith("always"):
                assert decide(key, lag) == "reference"
    def sensor(x, lag):
        y = delay(x, lag)
        return np.column_stack([y[:, :3], np.ones(STEPS), np.zeros((STEPS, 3)), y[:, -1]])
    m = np.array([[sensor(data[a], k) for a in ACTIONS] for k in (0, 2)])
    flags = np.zeros((2, len(ACTIONS), 4), dtype=int)
    v, p, ids = performance(data, m, flags, np.zeros((3*LAGS+1, 3)), u[0], [0, 2])
    assert v.shape == (2, len(METHODS), len(OUTCOMES))
    assert ids.shape == (2, len(METHODS))
    np.testing.assert_array_equal(v[1, 0], v[1, 1])
    assert v[1, METHODS.index("inverse"), 0] < v[1, METHODS.index("direct"), 0] < v[1, 0, 0]
    np.testing.assert_allclose(p[1, MODELS.index("estimated")], 0., atol=1.e-8)
    assert p[1, MODELS.index("wrong"), 1] > 0.
