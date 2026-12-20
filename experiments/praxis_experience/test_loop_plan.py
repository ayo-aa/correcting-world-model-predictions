"""Guarantee separate experiments, identical starting inputs and physical isolation."""
from pathlib import Path
import json

import numpy as np
import pytest

from closed_loop import array_hash, observation_hash, atomic, remembered
from loop_plan import (trials, conditions, freeze, NEW_TASKS, PRIMARY, RETAIN,
                       COMPARISONS, FAMILIES, regime)


def test_transfer_schedule_is_paired_and_balanced():
    table = trials()
    primary = [x for x in table.values() if x.scope == "primary"]
    assert len(primary) == 32 and len({r.index for r in primary}) == 32
    assert len(set(r.scene for r in table.values())) == len(table)
    assert all(x.origin != x.task for x in table.values())
    assert set(x.task for x in primary) == set(NEW_TASKS)
    for task in NEW_TASKS:
        both = [q for q in primary if q.task == task]
        assert len(both) == len(set(q.origin for q in both)) == len(set(q.family for q in both)) == 2
    for family in FAMILIES[1:5]:
        assert sum(x.family == family for x in primary) == 8
    files = [q.file(k) for q in table.values() for k in PRIMARY + COMPARISONS + RETAIN]
    assert len(set(files)) == len(files)
    with pytest.raises(ValueError):
        primary[0].file("oracle")


def test_two_modules_are_separate_and_keep_vertical_and_rotation_unchanged():
    task = trials()[0]
    names = ("raw", "anchor_active", "oracle")
    spec = dict(methods=names, beta=np.zeros((32, 6, 3, 6)),
                probes=-np.ones((32, 6, 3, 3), dtype=int), settings=np.arange(11900, 11932))
    b, _ = regime(11900+task.index, task.family)
    spec["beta"][task.index, 1, 2] = b
    spec["beta"][task.index, 1, 1] = b*.5
    spec["probes"][task.index, 1, 1] = [0, 7, -1]
    x = np.zeros((21, 12))
    x[:, 3:] = np.eye(3).ravel()
    on, plant = conditions(spec, task, "anchor_active")
    off, other = conditions(spec, task, "raw")
    np.testing.assert_array_equal(plant.parameters, other.parameters)
    assert not np.shares_memory(plant.parameters, on.parameters)
    np.testing.assert_array_equal(off.apply(x), x)
    changed = plant.apply(on.apply(x))
    np.testing.assert_array_equal(changed[:, 2:], x[:, 2:])
    np.testing.assert_allclose(changed[:, :2], plant.apply(x)[:, :2]*.5, atol=1.e-12)
    with pytest.raises(ValueError):
        conditions(spec, task, "oracle")


def test_cache_invalidates_on_every_input_and_frozen_protocol(tmp_path):
    obs = dict(camera=np.zeros((3, 2, 3), dtype=np.uint8), hand=np.array([.3]), descriptor="sim")
    base = observation_hash(obs, "move", 2020)
    for view in ("camera", "hand"):
        changed = dict(obs)
        changed[view] = changed[view]+1
        assert observation_hash(changed, "move", 2020) != base
    assert observation_hash(obs, "grip", 2020) != base
    assert observation_hash(obs, "move", 2021) != base
    assert array_hash(np.ones(2)) != array_hash(np.ones((1, 2)))
    dst = tmp_path/"memo.npz"
    atomic(dst, metadata="record", latent=np.ones((1, 1, 6, 40)), inputs=[base], checks=["ok"])
    assert remembered(dst, "record")[0][0] == base
    with pytest.raises(ValueError):
        remembered(dst, "other")
    assert freeze(tmp_path) == freeze(tmp_path)
    p = Path(tmp_path)/"protocol.json"
    saved = json.loads(p.read_text())
    assert saved["primary"] == list(PRIMARY)
    saved["primary"] = []
    p.write_text(json.dumps(saved))
    with pytest.raises(ValueError):
        freeze(tmp_path)
