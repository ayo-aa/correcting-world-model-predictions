"""Expose a single earlier movement from a separate Praxis calibration scene.

The two qualification recordings never enter the model fit or checkpoint
selection. These preselected decision points cover free reach, closing the
fingers, lift and carry. Commands are frozen before applying a local change.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from collect_response import (sensors, snapshot, reset_branch, execute, names_for,
                              sha, SETTINGS_SHA)
from response_design import FIT, HISTORY, HORIZON as H, MAX_OBJECTS as K, WORLDS, deliver

SOURCES = (("090-lift_cube-12990-nominal.npz", (21, 81, 105)),
           ("091-cube_in_tray-12991-nominal.npz", (21, 45, 69, 153)))
# Equal task weight in the primary support bank.
PRIMARY = (0, 2, 4, 5)


def capture(cfg, root, source, ticks):
    from praxis_sim.config import from_dict, SimConfig
    from praxis_sim.env import SimEnv
    filename = root / "experience-loop-v2" / source
    with np.load(filename, allow_pickle=False) as z:
        m = json.loads(str(z["metadata"]))
        assert m["group"] == "qualify" and m["method"] == "nominal"
        assert bool(z["finished"])
        u = np.column_stack((z["actual"], z["poses"][:, 12]))
        assert all(any(t <= p and p+H <= t+n for t, n, *_ in z["steps"]) for p in ticks)
        q, v = z["qpos"], z["qvel"]
    config = from_dict(SimConfig, cfg)
    config.task.name = m["task"]
    config.scene.assets_dir = os.environ["PRAXIS_SIM_CACHE"]
    scene = config.env_config()
    scene.render = False
    with SimEnv(scene) as env:
        obs = env.reset(m["scene"])
        assert m["prompt"] == env.prompt
        names = names_for(env)
        assert len(names) == 1
        bodies = [env.model.body(n).id for n in names]
        geometry = {env.model.geom(n).id: i for i,n in enumerate(names)}
        pads = {int(g): (1 if "left" in name else 2) for g, name in env.task._pad_ids.items()}
        ids = sorted(pads)
        assert min(env.model.geom_priority[ids]) > max(env.model.geom_priority[list(geometry)])
        base = env.model.geom_friction[ids,0].copy()
        h, obj, records = [], [], {}
        for t in range(len(u)+1):
            np.testing.assert_array_equal(q[t], env.data.qpos)
            np.testing.assert_array_equal(v[t], env.data.qvel)
            hand, pos = sensors(env, obs, bodies)
            h.append(hand)
            obj.append(pos)
            if t in ticks:
                records[t] = snapshot(env)
            if t < len(u):
                obs = env.step(u[t,:12], float(u[t,12]))
        results = []
        for t in ticks:
            seq, past = u[t:t+H], u[t-HISTORY:t]
            world = []
            for lag, friction in WORLDS:
                env.model.geom_friction[ids, 0] = base*friction
                reset_branch(env, records[t])
                issued = deliver(past, seq, lag)
                hand, pos, touch, flags, count = execute(env, issued, pads, geometry, bodies, records[t][0])
                assert not np.any(flags[2:4])
                if (lag, friction) == WORLDS[0]:
                    np.testing.assert_array_equal(hand, h[t+1:t+H+1])
                    np.testing.assert_array_equal(pos, obj[t+1:t+H+1])
                world.append((hand, pos, touch, count))
            env.model.geom_friction[ids, 0] = base
            results.append(dict(task=m["task"], scene=m["scene"], tick=t, past=past, requested=seq,
                           prior_hand=h[t-HISTORY:t+1], prior_obj=obj[t-HISTORY:t+1],
                           size=env.model.geom_size[list(geometry)].copy(), source=sha(filename),
                           **dict(zip(("hand", "obj", "touch", "checked"),
                                      map(np.stack, zip(*world, strict=True)), strict=True))))
        return results


def run(settings, root, dest):
    assert sha(settings) == SETTINGS_SHA
    assert not os.environ.get("SLURM_JOB_GPUS")
    cfg = json.loads(settings.read_text())["config"]
    result = [r for p,t in SOURCES for r in capture(cfg, root, p, t)]
    data = {k:np.stack([r[k] for r in result]) for k in result[0]}
    dest.mkdir(exist_ok=False, parents=True)
    np.savez_compressed(dest/"support.npz", **data, worlds=WORLDS, primary=PRIMARY)
    info = dict(samples=len(result), sha=sha(dest/"support.npz"), generator=sha(Path(__file__)),
                checks=int(data["checked"].sum()), primary=PRIMARY, worlds=WORLDS)
    print(info, flush=True)
    (dest/"complete.json").write_text(json.dumps(info, indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("settings", "root", "dest"):
        p.add_argument(key, type=Path)
    run(**vars(p.parse_args()))
