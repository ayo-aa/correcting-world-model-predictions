"""Construct two simulator settings that prior actions cannot distinguish.

One arm expands both horizontal directions by 5 percent. The other expands
the forward direction and contracts the lateral direction by 5 percent.
A forward movement and a stationary wrist turn yield identical targets in
both worlds. A third movement can test the missing direction. All branches
start from an identical physical reset. This is an existence demonstration.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import numpy as np

from calibration_map import HOME
from calibration_probes import free_pose
from grip_replay import initial_state
from loop_plan import sha, SETTINGS_SHA

SCENE = 16218
MOVES = ((200, 0, 0), (0, 0, 45), (145, 0, 0), (0, 175, 0), (0, -175, 0))
DYNAMICS = ((.05, .05), (.05, -.05))
SENSOR = .7


def programs():
    u = np.stack([free_pose(*p) for p in MOVES])
    return np.concatenate((u, np.repeat(u[:, -1:], 18, axis=1)), axis=1)


def shifted(u, d):
    out = np.array(u, dtype=float, copy=True)
    out[..., :2] += (u[..., :2]-HOME)*np.asarray(d)
    return out


def choose(previous, candidates):
    """Find the candidate with the most motion along the least tested direction."""
    p = (previous[..., :2]-HOME).reshape(-1, 2)
    _, _, vt = np.linalg.svd(p, full_matrices=False)
    extent = np.square(np.einsum("ctd,d->ct", candidates[..., :2]-HOME, vt[-1])).sum(1)
    return int(np.argmax(extent)), extent


def main(root, out):
    from praxis_sim.config import from_dict, SimConfig
    from praxis_sim.env import SimEnv
    cfg = root/"settings.json"
    assert sha(cfg) == SETTINGS_SHA
    c = from_dict(SimConfig, json.loads(cfg.read_text())["config"])
    c.task.name = "lift_cube"
    c.scene.assets_dir = os.environ["PRAXIS_SIM_CACHE"]
    spec = c.env_config()
    spec.render = False
    moves = programs()
    candidate, extent = choose(moves[:2], moves[2:])
    candidate += 2
    assert candidate == 3
    commands = np.stack([shifted(moves, v) for v in DYNAMICS])
    np.testing.assert_array_equal(commands[0, :3], commands[1, :3])
    actual = np.zeros((2, len(moves), 36, 7))
    positions = []
    with SimEnv(spec) as env:
        env.reset(SCENE)
        signature = initial_state(env)
        for j in range(2):
            states = []
            for k, path in enumerate(commands[j]):
                env.reset(SCENE)
                np.testing.assert_array_equal(initial_state(env), signature)
                x = []
                for i, action in enumerate(path):
                    obs = env.step(action[:12], float(action[12]))
                    actual[j, k, i] = obs.ee_pose
                    x.append(initial_state(env))
                r = env.summary()
                assert not (r["object_off_table"] or r["ik_misses"] or r["bad_rows"])
                states.append(np.stack(x))
            positions.append(np.stack(states))
    np.testing.assert_array_equal(positions[0][:3], positions[1][:3])
    np.testing.assert_array_equal(actual[0, :3], actual[1, :3])
    d = 1000.*np.linalg.norm(actual[0, ..., :2]-actual[1, ..., :2], axis=-1)
    contrast = 1000.*(actual[:, candidate, -1, 1]-actual[:, 4, -1, 1])
    result = dict(code=sha(__file__), scene=SCENE, commands=MOVES, scale_change=DYNAMICS,
                  identical_state_rows=3*len(moves[0]), choice=candidate, endpoint_distance=d[:, -1].tolist(),
                  selected_contrast_mm=contrast.tolist(), lower_bound_mm=float(abs(np.diff(contrast).item())/2.),
                  direction_energy=extent.tolist())
    out.mkdir(exist_ok=False)
    (out/"summary.json").write_text(json.dumps(result, indent=1, allow_nan=False)+"\n")
    np.savez_compressed(out/"counterexample.npz", commands=moves, transmitted=commands, observed=actual,
                        choice=candidate, endpoint=d[:, -1], energy=extent, contrast=contrast)
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    main(a.root, a.out)
