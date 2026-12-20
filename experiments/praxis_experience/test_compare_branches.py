"""Reconstruct the comparison grid and the error bounds from individual rows."""
from collections import Counter
import csv
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from compare_branches import PAIRS, split, verify_grid


def test_missing_and_duplicated_calls(monkeypatch):
    monkeypatch.setattr(split, "task_order", lambda: ("cup", "peg"))
    names = list(product(split.task_order(), split.SEEDS, split.CALLS))
    verify_grid(names)
    for bad in (names[1:], names + names[:1], names[1:] + names[-1:]):
        with pytest.raises(ValueError):
            verify_grid(bad)


@pytest.fixture(scope="module")
def panel():
    path = Path(__file__).parents[2] / "measurements/praxis/branches.csv"
    with path.open() as stream:
        return list(csv.DictReader(stream))


def test_each_comparison_uses_the_same_calls(panel):
    cells = Counter((r["factor"], int(r["left"]), int(r["right"])) for r in panel)
    assert cells == {(name, a, b): 108 for name, pairs in PAIRS.items() for a, b in pairs}
    tasks = {r["task"] for r in panel}
    assert len(tasks) == 18
    starts = set(product(tasks, split.SEEDS, split.CALLS))
    assert {(r["task"], int(r["scene"]), int(r["call"]), r["factor"],
             int(r["left"]), int(r["right"])) for r in panel} == {
        (*key, *cell) for key in starts for cell in cells
    }


def test_controls_and_physical_differences(panel):
    for r in panel:
        same_video = r["factor"] != "video"
        repeat = r["factor"] == "repeat"
        assert int(r["same_latent"]) == int(r["same_video"]) == same_video
        assert int(r["same_command"]) == int(r["same_final_state"]) == repeat
        if repeat:
            assert float(r["gripper_path_mm"]) == float(r["object_path_mm"]) == 0
    pairs = [r for r in panel if r["factor"] == "action"]
    assert sum(int(r["different_status"]) for r in pairs) == 8
    assert sum(int(r["different_end_status"]) for r in pairs) == 0
    for field, bound in (("gripper_path_mm", 3.97458575), ("object_end_mm", 4.71559285)):
        np.testing.assert_allclose(np.mean([float(r[field]) for r in pairs])/2, bound, atol=1e-7)


def test_video_alignment(panel):
    pairs = [r for r in panel if r["factor"] == "video"]
    assert sum(int(r["pre_alignment"]) > 0 for r in pairs) == 164
    assert sum(int(r["post_alignment"]) > 0 for r in pairs) == 154
