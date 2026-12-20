"""Tests for the native video timing intervention and its paired analysis."""
import numpy as np
import pytest

from native_tempo import CELLS, PILOTS
from native_tempo_score import analyze, full_pairs
from timing_probe import phases


def synthetic(gain=1.0, control=0.0):
    track = np.zeros((21, 13))
    track[:, 0] = np.arange(21) / 100.
    track[:, 3:12] = np.eye(3).ravel()
    tape = np.repeat(track[None], len(CELLS), axis=0)
    k, l = phases()
    delta = track[k, :3] - track[l, :3]
    for label, amount in zip(("first", "sham", "final", "final_sham", "half", "double"),
                              (gain, control, gain, control, gain/2., gain*2.), strict=True):
        tape[CELLS.index(label+"_plus"), :, :3] += amount * delta / 2.
        tape[CELLS.index(label+"_minus"), :, :3] -= amount * delta / 2.
    tape[-1] = tape[2]
    return tape, track, np.zeros((len(CELLS), 21, 10)), np.zeros((21, 10)), np.zeros(len(CELLS))


def test_signed_sham_and_orthogonal_response():
    values = synthetic(-.5, .25)
    rows = values[0]
    rows[2, :, 1] += .01
    rows[-1] = rows[2]
    result = analyze(*values)
    for ref in ("cpu", "h100"):
        assert result[ref]["first_net"] == pytest.approx(-.75)
        assert result[ref]["first"]["transverse_rms_mm"] == pytest.approx(10.)
        assert result[ref]["half"]["projection"] == pytest.approx(-.25)
        assert result[ref]["double"]["projection"] == pytest.approx(-1.)


@pytest.mark.parametrize("field,index", [(0, 1), (0, -1), (2, 1), (2, -1)])
def test_repeat_and_replay_integrity(field, index):
    values = synthetic()
    values[field][index, 0, 0] += .0001
    with pytest.raises(AssertionError):
        analyze(*values)


def test_incomplete_seeds_excluded_and_paired_means():
    data = {}
    for idx, gain in enumerate((1., .5, -1., 0., 8.)):
        x = analyze(*synthetic(gain, .25))
        data[PILOTS[idx]] = dict(x, complete=True, scene=2000+idx//2)
    result = full_pairs(data, PILOTS)
    v = result["cpu"]["first_net"]
    assert result["pairs"] == 2 and result["complete"] == 5
    assert not result["all_present"]
    assert v["interval"][0] == pytest.approx(-.125)
    np.testing.assert_allclose(v["by_pair"], [.50, -.75])
    assert v["positive_pairs"] == 1
