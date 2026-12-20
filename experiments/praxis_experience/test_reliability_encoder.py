"""Verify which frames enter the encoder and where errors are measured."""
import numpy as np
import pytest

from reliability_capture import PIXELS, TIMES, pool
from reliability_encoder import clips, mse, measure, SHAPE, STARTS, FRAMES


def test_encoder_latency_and_baseline():
    video = np.arange(FRAMES, dtype=np.uint8).reshape(-1, 1, 1, 1)
    real = np.broadcast_to(video, (FRAMES,)+PIXELS)
    pred = real+4
    tape = dict(observed_canvas=real, predicted_canvas=pred, seed=4,
                observed_tick=STARTS[1]+np.arange(FRAMES))
    rgb = dict(seed=[2, 4], call=[0, 1], tick=STARTS,
               now=[None, pool(real[0])], before=[None, pool(real[list(TIMES)])],
               guess=[None, pool(pred[list(TIMES)])])
    x, y, z = clips(tape, rgb, 1)
    np.testing.assert_array_equal(x, real)
    np.testing.assert_array_equal(y, pred)
    np.testing.assert_array_equal(z, 0)
    tape["observed_tick"] += 1
    with pytest.raises(AssertionError):
        clips(tape, rgb, 1)


def test_encoder_spatial_mean():
    x = np.zeros(SHAPE, dtype=np.float32)
    y = x.copy()
    y[:, :, 1, :, :13] = 4
    z = x.copy()+1
    values = measure([x, y, z])
    np.testing.assert_array_equal(values[0], [0, 8, 0, 0, 0])
    np.testing.assert_array_equal(values[1], 1)
    np.testing.assert_array_equal(values[2], [1, 5, 1, 1, 1])
    with pytest.raises(ValueError):
        mse(x[0], y)
    with pytest.raises(ValueError):
        mse(x+np.nan, y)
