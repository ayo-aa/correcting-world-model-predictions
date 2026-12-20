"""Encode visible target geometry at a grip decision, without stepping the robot.

The task prompt fixes the active objects and fixtures. Coordinates use current
measurements. Simulator geometry is privileged input to all matched controls.
The critic only sees the vectors. The simulator owns terminal success.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import numpy as np

from collect_response import SETTINGS_SHA, names_for, sha
from placement_goal import extract
from response_design import GROUP, MAX_OBJECTS as K


def encode(env, xyz, size, mask):
    """One target row per tracked object, left at zero for distractors."""
    names = names_for(env)
    n = len(names)
    np.testing.assert_array_equal(mask, np.arange(K) < n)
    np.testing.assert_allclose(size[:n], [env.model.geom(name).size for name in names],
                               atol=1.e-7, rtol=0.)
    task = env.task
    name = task.name
    table = task.cfg.table_top_z
    g = np.zeros((K, 8), np.float32)

    def add(i, center, xy, z, direction=1., release=1.):
        assert 0 <= i < n and xy >= 0. and z >= 0.
        g[i] = (1., *(np.asarray(center) - xyz[i]), xy, z, direction, release)

    if name in ("lift_cube", "pick_color_block"):
        i = 0
        if name == "pick_color_block":
            from praxis_sim.suite_hard import block_name
            words = [s for s in env.prompt.lower().replace(".", "").split() if s in task.colours]
            assert words == [task.target]
            i = names.index(block_name(words[0]))
        height = table + size[i, 2] + task.cfg.lift_height
        add(i, (*xyz[i, :2], height), 0., 0., 0., 0.)
    elif name in ("move_block", "cube_on_plate", "cube_on_small_plate", "cube_on_color", "cube_in_tray"):
        center = task.place_target()
        if name == "move_block":
            # A representative point 30 mm beyond the one-sided boundary.
            tol, z = .030, .010
        elif name == "cube_on_color":
            tol, z = task.tolerance, .005
        elif name == "cube_in_tray":
            tol, z = task.inside / 2 - .020, .006
        else:
            tol, z = task.plate_half[0] - getattr(task, "edge_margin", 0.), .010
        add(0, center, tol, z)
    elif GROUP[name] in ("bowl", "stack"):
        spec = extract(env, names)
        for i in spec.active:
            if GROUP[name] == "bowl":
                center = (*spec.bowl, table + spec.half[i])
                if name == "block_out_of_bowl":
                    add(i, center, task.out_distance, .010, -1.)
                else:
                    small = name == "block_in_small_bowl"
                    center = (*spec.bowl, center[-1] + (.006 if small else 0.))
                    add(i, center, spec.radius - spec.half[i], .012 if small else .030)
            else:
                base = spec.base
                if name == "stack_three_blocks":
                    # Any order is valid. Each block has a local possible support.
                    base = min((j for j in spec.active if j != i),
                               key=lambda j: np.linalg.norm(xyz[i, :2] - xyz[j, :2]))
                    tol = .025
                else:
                    tol = .015 if name == "stack_small_block" else spec.half[base]
                assert 0 <= base < n and base != i
                center = xyz[base] + np.array([0., 0., spec.half[base] + spec.half[i]])
                add(i, center, tol, .012)
    else:
        raise ValueError(f"Missing target specification for {name}")
    assert np.isfinite(g).all() and g[:, 0].sum() > 0.
    return g


def goals(root, records, x):
    """Read only the original task description and geometry at reset."""
    from praxis_sim.config import SimConfig, from_dict
    from praxis_sim.env import SimEnv
    path = Path(root) / "runs/option-b-capture-v2/settings.json"
    assert sha(path) == SETTINGS_SHA
    cfg = json.loads(path.read_text())["config"]
    m = len(x["mask"])
    assert sorted(r["index"] for r in records if r["index"] is not None) == list(range(m))
    result = np.empty((m, K, 8), np.float32)
    for task in sorted(set(r["task"] for r in records)):
        config = from_dict(SimConfig, cfg)
        config.task.name = task
        config.scene.assets_dir = os.environ["PRAXIS_SIM_CACHE"]
        spec = config.env_config()
        spec.render = False
        with SimEnv(spec) as env:
            for r in records:
                i = r["index"]
                if i is None or r["task"] != task:
                    continue
                env.reset(int(r["scene"]))
                if r.get("prompt"):
                    assert env.prompt == r["prompt"]
                result[i] = encode(env, x["prior_obj"][i, -1], x["size"][i], x["mask"][i])
    return result
