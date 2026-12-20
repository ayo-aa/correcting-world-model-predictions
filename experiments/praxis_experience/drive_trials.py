"""Replay thirteen finger controllers under sustained asymmetric drive response.

Every branch starts at tick 21 with the same simulator state. An approach on the
original trajectory anchors a separate 36-step observation window. Each trial runs
to the original stop even when the task succeeds earlier.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

import drive_control
import drive_response
from drive_response import DELAYS, REGIMES
import timing_replay as replay
from timing_replay import HERE, SETTINGS_SHA, require, sha

SWITCH = 21
WINDOW = 36
CANDIDATES = tuple((d, r) for d in DELAYS for r in range(len(REGIMES))) + ((-1, -1),)
FORMAT = "drive-trials-v1"


def _settings(delay, regimes):
    require(isinstance(delay, (int, np.integer)) and delay in DELAYS, "Choose arm delay 0, 2 or 4.")
    require(len(regimes) > 0 and len(regimes) == len(set(regimes))
            and all(isinstance(k, (int, np.integer)) and 0 <= k < len(REGIMES) for k in regimes),
            "Choose distinct response regimes from 0 through 3.")


def _candidates(u):
    """Compile once per layout and check the original request and all arm trajectories."""
    past, request = u[:SWITCH], u[SWITCH:]
    menu = drive_control.menu(past, request)
    robust = drive_control.robust(past, request)
    require(menu.shape == (len(DELAYS), len(REGIMES), *request.shape) and robust.shape == request.shape,
            "Unexpected drive controller output shape.")
    np.testing.assert_array_equal(menu[0, 0], request)
    plans = np.concatenate((menu.reshape(-1, *request.shape), robust[None]), 0)
    require(np.isfinite(plans).all() and np.all(plans[:, :, :12] == request[None, :, :12])
            and np.all((0. <= plans[:, :, 12]) & (plans[:, :, 12] <= 1.)), "Invalid candidate command.")
    return plans


def _delivery(u, plan, delay, regime):
    """Audit the delay queue and every filter transition, including command block boundaries."""
    rates = REGIMES[regime]
    physical = drive_response.transmit(u[:SWITCH], plan, delay, rates)
    np.testing.assert_array_equal(physical[:, :12], u[SWITCH - delay:len(u) - delay, :12])
    previous = np.r_[float(u[SWITCH - 1, 12]), physical[:-1, 12]]
    desired = plan[:, 12].astype(float)
    rate = np.where(desired >= previous, *rates)
    expected = np.where(rate == 1., desired, previous + rate * (desired - previous))
    np.testing.assert_array_equal(physical[:, 12], expected)
    return physical


def _tracker(env, body, geom):
    """Track a free box and test the exterior camera ray to its center."""
    import mujoco
    model = env.model
    start = int(model.body_dofadr[body])
    require(start >= 0 and model.body_dofnum[body] == 6 and np.all(model.body_ipos[body] == 0.)
            and model.body_mass[body] > 0., "The target needs a free joint centered on its mass.")
    cam = model.camera("exterior").id
    origin = env.data.cam_xpos[cam].copy()
    rotation = env.data.cam_xmat[cam].reshape(3, 3).copy()
    half_y = np.tan(np.deg2rad(model.cam_fovy[cam]) / 2.)
    half_x = half_y * env.cfg.scene.image_width / env.cfg.scene.image_height
    groups = mujoco.MjvOption().geomgroup.copy()
    hit = np.empty(1, np.int32)

    def visible(point):
        delta = point - origin
        x, y, z = delta @ rotation
        if z >= 0 or abs(x) > -z * half_x or abs(y) > -z * half_y:
            return False
        distance = mujoco.mj_ray(model, env.data, origin, delta / np.linalg.norm(delta),
                                 groups, True, -1, hit)
        return distance >= 0. and hit[0] == geom

    return SimpleNamespace(velocity=slice(start, start + 3), mass=float(model.body_mass[body]), visible=visible)


def _outcome(hit, conditions):
    """Measure the task predicate at the fifteenth follow-up tick and across the entire interval."""
    end = len(conditions) - 1
    require(hit is None or 0 <= hit <= end, "Invalid absolute success tick.")
    available = hit is not None and hit + 15 <= end
    return dict(success=hit is not None, success_tick=-1 if hit is None else int(hit),
                retained=np.int8(conditions[hit + 15] if available else -1),
                continuous_retention=np.int8(conditions[hit:hit + 16].all() if available else -1),
                late_success=hit is not None and not available, final_condition=bool(conditions[-1]))


def _window(values, first):
    """Use one fixed clock for all branches and pad missing observations with zeros."""
    output = np.zeros((WINDOW, *values.shape[1:]), dtype=values.dtype)
    if first is not None:
        selected = values[first + 1:first + 1 + WINDOW]
        output[:len(selected)] = selected
    return output


def _branch(env, base, physical, nominal):
    replay.reset_branch(env, base.record)
    require(np.array_equal(env.data.qpos, base.q[SWITCH]) and np.array_equal(env.data.qvel, base.v[SWITCH]),
            "The restored simulator state differs from the common prefix.")
    if nominal:
        np.testing.assert_array_equal(physical, base.u[SWITCH:])
    hand = base.ref[0].copy()
    obj = base.ref[1].copy()
    touch = base.ref[2].copy()
    conditions = base.conditions.copy()
    visible = np.zeros(WINDOW, dtype=bool)
    velocity_diff = np.empty((len(physical), 3), dtype=float)
    tracker, target, first = base.tracker, base.target, base.first
    hit = env.task.status.success_tick
    checks = 0
    for i, cmd in enumerate(physical):
        t = SWITCH + i + 1
        obs = env.step(cmd[:12], float(cmd[12]))
        require(obs.tick == t, "The simulator clock lost a command.")
        hand[t], obj[t] = replay.sensors(env, obs, base.bodies)
        touch[t], count = replay.contacts(env, base.pads, base.geometry)
        checks += count
        conditions[t] = env.task.condition(env.data, obs.grip)
        if hit is None and obs.status.success:
            hit = t
        velocity_diff[i] = env.data.qvel[tracker.velocity] - base.v[t, tracker.velocity]
        if first is not None and first < t <= first + WINDOW:
            visible[t - first - 1] = tracker.visible(obj[t, target])
        if nominal:
            replay._match_state(env, obs, t, base.q, base.v)
            require(np.array_equal(hand[t], base.ref[0][t]) and np.array_equal(obj[t], base.ref[1][t])
                    and np.array_equal(touch[t], base.ref[2][t]) and obs.status.success == base.ref[3][t],
                    f"Nominal measurements differ at tick {t}.")
    require(env.arm.bad_rows == base.record[0][4] and env.task.status.success_tick == hit,
            "A command failed or the observed success tick differs from the task latch.")
    if nominal:
        require(env.summary() == base.summary, "Nominal simulator summary differs from the recording.")
    after = slice(SWITCH + 1, None)
    delta = hand[after] - base.ref[0][after]
    errors = 1000. * np.linalg.norm(obj[after] - base.ref[1][after], axis=-1)
    pad = touch[after, target]
    other = np.delete(touch[after], target, axis=1)
    return dict(**_outcome(hit, conditions), conditions=conditions[after],
                pinch_mm=1000. * np.linalg.norm(delta[:, 4:7], axis=1).mean(),
                grip_mae=np.abs(delta[:, 3]).mean(), object_mm=errors.mean(), target_mm=errors[:, target].mean(),
                target_final_mm=errors[-1, target],
                target_lift_mm=1000. * (obj[SWITCH:, target, 2].max() - obj[SWITCH, target, 2]),
                net_momentum_difference_ns=tracker.mass * np.linalg.norm(velocity_diff, axis=1).max(),
                target_contact_ticks=np.count_nonzero(pad), target_both_ticks=np.count_nonzero(pad == 3),
                other_contact_ticks=np.count_nonzero(np.any(other, axis=1)), checked=checks,
                ik_misses=env.arm.ik_misses - base.record[0][3], object_off_table=bool(env.task.status.failed),
                target_visible=visible, target_position=_window(obj[:, target], first).astype("f4"),
                target_touch=_window(touch[:, target], first), pinch=_window(hand[:, 4:7], first).astype("f4"),
                grip=_window(hand[:, 3], first).astype("f4"), delivered_grip=physical[:, 12].copy())


def evaluate(env, path, panel, delay, regimes):
    """Replay all regimes and candidate commands on a single verified source layout."""
    _settings(delay, regimes)
    meta, u, q, v, z = replay._inputs(path, panel)
    require(len(u) > SWITCH and z["tick"][0] == SWITCH, "The recording must include the common switch.")
    first = replay.trigger(z)
    obs = env.reset(meta["scene"])
    require((env.prompt, env.task.name) == (meta["prompt"], meta["task"]), "The task or prompt changed.")
    names = replay.names_for(env)
    bodies = [env.model.body(name).id for name in names]
    geometry = {env.model.geom(name).id: i for i, name in enumerate(names)}
    pads = {int(g): 1 if "left" in name else 2 for g, name in env.task._pad_ids.items()}
    require(len(names) == len(geometry) > 0 and len(pads) == 4 and set(pads.values()) == {1, 2},
            "Unexpected object or finger geometry.")
    np.testing.assert_array_equal(env.model.geom_size[list(geometry)], z["size"])
    record, ref = replay._reference(env, meta, u, q, v, z, SWITCH, obs, pads, geometry, bodies)
    anchor = SWITCH if first is None else first
    target = int(np.linalg.norm(ref[1][anchor] - ref[0][anchor, 4:7], axis=1).argmin())
    tracker = _tracker(env, bodies[target], list(geometry)[target])
    conditions = np.zeros(len(u) + 1, dtype=bool)
    if ref[3][SWITCH]:
        # Retain an early hit even when its follow-up period overlaps the prefix.
        obs = env.reset(meta["scene"])
        for t in range(SWITCH + 1):
            replay._match_state(env, obs, t, q, v)
            conditions[t] = env.task.condition(env.data, obs.grip)
            if t < SWITCH:
                obs = env.step(u[t, :12], float(u[t, 12]))
    base = SimpleNamespace(record=record, ref=ref, bodies=bodies, pads=pads, geometry=geometry,
                           u=u, q=q, v=v, summary=meta["summary"], first=first, target=target,
                           tracker=tracker, conditions=conditions)
    plans = _candidates(u)
    cells = []
    for regime in regimes:
        for c, request in enumerate(plans):
            physical = _delivery(u, request, delay, regime)
            cells.append(_branch(env, base, physical, delay == regime == c == 0))
    data = {}
    for key in cells[0]:
        values = np.stack([item[key] for item in cells])
        data[key] = values.reshape(len(regimes), len(CANDIDATES), *values.shape[1:])
    valid = _window(np.ones(len(u) + 1, dtype=bool), first)
    nominal = delay == 0 and 0 in regimes
    row = dict(task=meta["task"], scene=meta["scene"], role=meta["role"], file=path.name,
               source=str(z["source"]), panel=sha(panel), first=first, switch=SWITCH,
               original_steps=len(u), remaining=len(u) - SWITCH, valid_ticks=int(valid.sum()),
               target=target, branches=len(cells), steps=len(cells) * (len(u) - SWITCH),
               contacts=int(data["checked"].sum()), nominal_verified=True if nominal else None)
    data.update(task=row["task"], scene=row["scene"], role=row["role"], source=row["source"],
                panel=row["panel"], source_file=row["file"], delay=delay, regimes=regimes,
                rates=[REGIMES[r] for r in regimes], candidates=CANDIDATES, switch=SWITCH,
                first=-1 if first is None else first, original_steps=len(u), remaining=row["remaining"],
                objects=names, size=z["size"].astype("f4"), target=target, target_mass=tracker.mass,
                initial_obj=ref[1][0].astype("f4"), approach_obj=ref[1][anchor].astype("f4"),
                approach_hand=ref[0][anchor].astype("f4"), valid=valid,
                original_target=_window(ref[1][:, target], first).astype("f4"),
                original_pinch=_window(ref[0][:, 4:7], first).astype("f4"),
                original_grip=_window(ref[0][:, 3], first).astype("f4"),
                requested_grip=plans[:, :, 12].copy())
    require(all(np.isfinite(a).all() for a in data.values() if isinstance(a, np.ndarray)
                and np.issubdtype(a.dtype, np.floating)), "Nonfinite drive response.")
    return data, row


def worker(job):
    from praxis_sim.config import SimConfig, from_dict
    from praxis_sim.env import SimEnv
    config, source, panel, dest, delay, regimes = job
    cfg = from_dict(SimConfig, config)
    with np.load(panel, allow_pickle=False) as z:
        cfg.task.name = str(z["task"])
    cfg.scene.assets_dir = os.environ["PRAXIS_SIM_CACHE"]
    spec = cfg.env_config()
    spec.render = False
    with SimEnv(spec) as env:
        data, row = evaluate(env, source, panel, delay, regimes)
    target = dest / source.name
    partial = target.with_suffix(".partial")
    with partial.open("xb") as f:
        np.savez_compressed(f, **data)
    partial.replace(target)
    row["sha"] = sha(target)
    print(row["scene"], row["task"], row["first"], row["steps"], flush=True)
    return row


def run(runs, panel, dest, delay, regimes=(0, 1, 2, 3), workers=12):
    import mujoco
    _settings(delay, regimes)
    runs, panel, dest = map(Path, (runs, panel, dest))
    if panel.parent == Path("."):
        panel = runs / panel
    require(not os.environ.get("SLURM_JOB_GPUS"), "Use a CPU allocation.")
    require(0 < workers <= int(os.environ.get("SLURM_CPUS_PER_TASK", workers)), "Invalid worker count.")
    require(not dest.exists(), f"The destination already exists at {dest}.")
    settings = runs / "option-b-capture-v2/settings.json"
    require(sha(settings) == SETTINGS_SHA, "Simulator settings changed.")
    config = json.loads(settings.read_text())["config"]
    jobs = replay._jobs(runs, panel)
    work = [(config, src, p, dest, delay, tuple(regimes)) for src, p in jobs]
    dest.mkdir(parents=True, exist_ok=False)
    if workers == 1:
        rows = [worker(job) for job in work]
    else:
        with ProcessPoolExecutor(max_workers=min(len(work), workers)) as pool:
            rows = list(pool.map(worker, work))
    require(len({r["scene"] for r in rows}) == len(work)
            and all(sha(dest / r["file"]) == r["sha"] for r in rows), "Missing or mismatched results.")
    programs = ("drive_control.py", "drive_response.py", "timing_replay.py", "contact_panel.py",
                "contact_tape.py", "contact_scenes.py", "collect_response.py", "local_branches.py",
                "grip_replay.py", "praxis_factorial.py", "response_design.py")
    report = dict(format=FORMAT, code=sha(Path(__file__)), programs={k: sha(HERE / k) for k in programs},
                  settings=SETTINGS_SHA, source=sha(runs / "contact-scenes-v1/complete.json"),
                  panel=sha(panel / "complete.json"), panel_name=panel.name, job=os.environ.get("SLURM_JOB_ID"),
                  versions=dict(python=sys.version.split()[0], numpy=np.__version__, mujoco=mujoco.__version__),
                  switch=SWITCH, delay=int(delay), regimes=list(map(int, regimes)),
                  rates=[REGIMES[r] for r in regimes], candidates=CANDIDATES, robust=len(CANDIDATES)-1,
                  window=WINDOW, layouts=len(rows), branches=sum(r["branches"] for r in rows),
                  steps=sum(r["steps"] for r in rows), contacts=sum(r["contacts"] for r in rows),
                  nominal_verified=sum(r["nominal_verified"] is True for r in rows),
                  missing36=[r["scene"] for r in rows if r["valid_ticks"] < WINDOW], rows=rows,
                  notes=["Rows follow the supplied true regimes. Columns follow candidate delay and regime.",
                         "Column zero uses the original commands. The final column uses the robust controller.",
                         "Every candidate runs from tick 21 to the end of the source recording.",
                         "Success ticks are absolute. Missing success and unavailable retention use -1.",
                         "Retention checks the task predicate fifteen ticks after success.",
                         "The target is nearest the original pinch at the first qualifying approach.",
                         "A missing approach uses the tick 21 target and an empty window mask.",
                         "Window samples begin one tick after approach. Positions use metres.",
                         "Visibility tests the exterior camera ray to the target center.",
                         "Touch codes use bit 1 for the left pad and bit 2 for the right pad.",
                         "Mean errors compare every post-switch observation with the original at the same tick.",
                         "net_momentum_difference_ns gives the peak norm of the target momentum difference."])
    pending = dest / "complete.partial"
    pending.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    pending.replace(dest / "complete.json")
    print("Complete", len(rows), report["branches"], report["steps"], flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("runs", "panel", "dest"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--delay", type=int, choices=DELAYS, required=True)
    parser.add_argument("--regimes", type=int, nargs="+", choices=range(len(REGIMES)), default=[0, 1, 2, 3])
    parser.add_argument("--workers", type=int, default=12)
    run(**vars(parser.parse_args()))
