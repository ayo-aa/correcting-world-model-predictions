"""Exercise the pairing checks and preserve losses alongside gains."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest

import compare_draws as draws


def pair(tmp_path, monkeypatch, **edits):
    task = draws.TASKS[0]
    monkeypatch.setattr(draws, "TASKS", [task])
    monkeypatch.setattr(draws, "SPLITS", {"eval": [2200]})
    name = f"{task}-2200"
    for offset in (0, 101):
        out = tmp_path / str(offset)
        out.mkdir()
        event = 12 if offset == 0 else None
        row = dict(name=name, task=task, scene=2200, split="eval", offset=offset,
                   job=str(1234 + offset), gpu="test device", calls=1, ticks=21, eligible=1, passed=True, maximum_error=0.,
                   first_drift=None, success_match=True, success=event is not None,
                   first_success=event, original_success_tick=event, names=["block"])
        arrays = dict(start=[0], hand0=[0], object0=[[1, np.nan]], call=[0],
                      seed=[2200000+offset], tick=[0])
        if offset:
            for key, value in edits.items():
                (arrays if key in arrays else row)[key] = value
        np.savez(out / f"{name}.npz", metadata=json.dumps(row), **arrays)
    return list(draws.compare(tmp_path / "0", tmp_path / "101"))


def test_preserve_a_lost_success(tmp_path, monkeypatch):
    row, = pair(tmp_path, monkeypatch)
    assert (row["first_success"], row["repeat_success"]) == (1, 0)


@pytest.mark.parametrize("change", [
    {"gpu": " "}, {"job": "missing"}, {"scene": 2201}, {"split": "pilot"}, {"seed": [2200000]}, {"hand0": [1]},
    {"maximum_error": 0.5}, {"success": True}, {"names": ["cup"]}, {"tick": [1]},
])
def test_reject_unmatched_draws(tmp_path, monkeypatch, change):
    with pytest.raises(ValueError):
        pair(tmp_path, monkeypatch, **change)


def test_reconstruct_the_paired_counts():
    path = Path(__file__).parents[2] / "measurements/praxis/draws.csv"
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len({(r["task"], r["scene"]) for r in rows}) == len(rows) == 88
    for split, expected in [(None, (42, 14, 18, 14)), ("eval", (7, 3, 2, 4))]:
        selected = [r for r in rows if split is None or r["split"] == split]
        pairs = [2*int(r["first_success"]) + int(r["repeat_success"]) for r in selected]
        assert tuple(np.bincount(pairs, minlength=4)) == expected
    assert sum(int(r["first_ticks"]) for r in rows) == 33390
    assert sum(int(r["repeat_ticks"]) for r in rows) == 34446

    assert {r["first_gpu"] for r in rows} == {"NVIDIA H100 NVL"}
    assert {r["repeat_gpu"] for r in rows} == {"NVIDIA H100 PCIe"}
    assert {r["repeat_job"] for r in rows} == {"14498071"}
    assert {j: sum(r["first_job"] == j for r in rows) for j in {r["first_job"] for r in rows}} == {
        "14322742": 35, "14325324": 16, "14368088": 37
    }
