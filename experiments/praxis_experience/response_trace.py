"""Reproduce a saved extreme displacement and examine nearby interventions.

Use the exact native prefix and check two independently collected outcomes.
Vary only the requested downward increment and finger closure. Save position,
simulator contact flags, gripper opening and the first sign of failure at every
control tick. This is a sensitivity analysis on a selected failure.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import numpy as np

from arm_branches import verify_frame
from contact_sweep import contact, GRID, H, identify, schedule, sha
from local_branches import snap, restore

NAME = "peg_in_hole_6mm-2200.npz"
CALL = 2
MOVES = np.arange(0., 16.001, .25)
GRIP = np.array([.50, .60, .70, .80, .85, .90, .95, .97, .98, .99, 1.])
FIELDS = ("x", "y", "z", "finger", "pinch_x", "pinch_y", "pinch_z",
          "contact", "failed", "bad", "ik")


def branch(env, body, lookup, ref, pose, grip):
    restore(env, ref)
    out = []
    for u, g in zip(pose, grip, strict=True):
        obs = env.step(u, float(g))
        out.append([*env.data.xpos[body], obs.grip, *env.arm.pinch(),
                    int(contact(env.data, lookup)[0]), int(env.task.status.failed),
                    env.arm.bad_rows-ref[4], env.arm.ik_misses-ref[3]])
    return np.array(out)


def trace(env, tape, result, sweep=True):
    tick = int(tape["start"][CALL])
    assert tick == int(result["tick"][CALL]) == 45
    env.reset(2200)
    names = ["blue_peg"]
    body = env.model.body(names[0]).id
    lookup = identify(env, names)
    verify_frame(env, tape, 0, [body])
    for j in range(tick):
        env.step(tape["pose"][j], float(tape["grip"][j]))
        verify_frame(env, tape, j+1, [body])
    ref = snap(env)
    x0 = env.data.xpos[body].copy()
    pinch = env.arm.pinch().copy()
    u, g = schedule(tape["pose"][tick:tick+21], tape["grip"][tick:tick+21])
    all_branches = []
    for condition, axis in ((0, 0), (0, 6), (3, 0), (3, 6)):
        branch_id = GRID.index((condition, axis))
        out = branch(env, body, lookup, ref, u[axis], g[condition])
        np.testing.assert_array_equal(out[[5, 11], :3].astype("f4"), result["positions"][CALL, branch_id, :, 0])
        np.testing.assert_array_equal(out[:, 7], result["contacts"][CALL, branch_id, 1:, 0])
        assert int(out[-1, 8]) == int(result["flags"][CALL, branch_id, 0])
        all_branches.append(out)
    total = np.stack(all_branches)
    assert not total[:, :, -2:].any()
    assert total[3, -1, 8] and not total[:3, -1, 8].any()
    response = {}
    if sweep:
        trials = []
        for distance in MOVES:
            a = u[6].copy()
            a[:, 2] = u[0, :, 2]+distance/12.*(u[6, :, 2]-u[0, :, 2])
            trials.append([branch(env, body, lookup, ref, a, np.full(H, grip)) for grip in GRIP])
        table = np.asarray(trials)
        assert np.isfinite(table).all() and not table[..., -2:].any()
        np.testing.assert_array_equal(table[MOVES == 12., -1][0], total[-1])
        response = dict(grid=table, depth=MOVES, force=GRIP)
    return dict(traces=total, start=x0, initial_pinch=pinch, commands=u[[0, 6]], closure=g[[0, 3]],
                columns=FIELDS, tick=tick, **response)


def run(root, out, quick):
    from praxis_sim.config import from_dict, SimConfig
    from praxis_sim.env import SimEnv
    cfg = from_dict(SimConfig, json.loads((root/"runs/option-b-capture-v2/settings.json").read_text())["config"])
    cfg.scene.assets_dir = os.environ["PRAXIS_SIM_CACHE"]
    cfg.task.name = "peg_in_hole_6mm"
    scene = cfg.env_config()
    scene.render = False
    source = root/"runs/experience-tapes-v1"/NAME
    archive = root/"runs/experience-contact-v1"/NAME
    with np.load(source, allow_pickle=False) as a, np.load(archive, allow_pickle=False) as b:
        assert str(b["source"]) == sha(source) and str(b["original"]) == str(a["original_sha"])
        with SimEnv(scene) as env:
            x = trace(env, dict(a), dict(b), not quick)
    out.mkdir(exist_ok=True, parents=True)
    path = out/NAME
    with path.with_suffix(".tmp").open("xb") as f:
        np.savez_compressed(f, **x, source=sha(source), reference=sha(archive),
                            code=sha(__file__), job=os.environ.get("SLURM_JOB_ID", "local"))
    path.with_suffix(".tmp").replace(path)
    print("Verified", NAME, int(x["tick"]), x["traces"][:, -1, 8], flush=True)
    if not quick:
        print("Failed trials", int(x["grid"][:, :, -1, 8].sum()), "of", len(MOVES)*len(GRIP))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    run(args.root, args.out, args.quick)
