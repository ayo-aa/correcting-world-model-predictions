"""Audit sensor selection, signed effects and replay alignment."""
import os
from pathlib import Path

import numpy as np
import pytest

from contact_diagnosis import diagnose
from measured_training import candidates
from sensor_geometry import fingers, pixels
from spectrum_data import gather, measure, COUNT
from test_measured_feedback import setup


def test_separate_contact_changes_and_motion():
    c = np.zeros((2, 23, 13), np.uint8)
    c[1, 13, 6] = 3
    c[1, 14, 7] = 4
    c[1, 15, 8] = 1
    y = np.zeros((2, 23, 3))
    y[1, 13:16, 2] = [6., 7., 5.]
    q = dict(scene=np.array([2000, 2001]), task=np.array(["a", "b"]), contact=c, displacement=y)
    r = diagnose(q)
    assert r["all"]["over_5"]["paths"] == 2
    assert r["b"]["over_5"]["pad"] == 1
    assert r["all"]["over_2"]["touch"] == 2
    assert r["all"]["over_2"]["both"] == 1
    assert r["all"]["exact_zero"] == 9
    q["contact"][1, 16, 0] = 2
    with pytest.raises(AssertionError):
        diagnose(q)


def test_spectrum_measurement_requires_matching_object_and_view():
    x = setup(4)
    h = np.repeat(x["hand"][:, None], COUNT+1, axis=1)
    point = fingers(h)
    point[:, 1:, 2] -= np.arange(COUNT)*.001
    camera = np.zeros((4, COUNT+1, 2, 2, 3, 8))
    camera[:, :, 0, :, 2, 0] = 1.
    camera[:, :, 0, :, 2, 1:3] = pixels(h, point)
    camera[2, 7, 0, 1] = 0.
    index = np.array([2, -1, 2, 2])
    result = measure(x, index, h, camera)
    np.testing.assert_array_equal(result["ok"].sum(1), [10, 0, 9, 10])
    np.testing.assert_allclose(result["motion"][0, :, 2], -np.arange(COUNT), atol=1.e-8)
    np.testing.assert_allclose(result["motion"][2, 6], 0.)
    with pytest.raises(ValueError):
        measure(x, index, h[:, :-1], camera)


def test_partial_collection_matches_the_tape():
    root = Path(os.environ.get("PRAXIS_RECORDINGS", "."))
    if not (root/"spectrum/peg_in_hole_6mm-2100.npz").exists():
        pytest.skip("This check uses archived CPU sensor records")
    q, z, _ = gather(root, False)
    assert q["displacement"].shape == z["motion"].shape
    assert len(q["scene"]) == z["sensor"].shape[0]
    assert set(q["split"]) == {"train"}
    m = candidates(q)
    q["displacement"].fill(np.nan)
    q["flags"][:] = False
    z["motion"].fill(np.nan)
    n = candidates(q)
    for label in ("relative", "geometry", "video"):
        np.testing.assert_array_equal(m.select(label), n.select(label))
    np.testing.assert_array_equal(m.endpoints, n.endpoints)
