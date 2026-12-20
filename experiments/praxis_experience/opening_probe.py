"""Collect five common-state practice movements under arm and finger changes.

Every intervention starts at tick 21 of an ordinary archived episode. Commands
and measured responses remain separate. No scene is selected by its response.
The collector reads fitting, validation and practice panels only.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from collect_response import (SETTINGS_SHA, contacts, names_for, reset_branch,
                              sensors, sha, snapshot)
from contact_panel import LABELS as CONTACT_LABELS, LEVELS, source_history
from contact_scenes import filename, plan
from critic_rollouts import output_lock, save_rollout, write_json
from drive_response import DELAYS, REGIMES, transmit
from grip_replay import initial_state
from response_design import HISTORY, HORIZON as H, MAX_OBJECTS as K

TICK = 21
LABELS = ("original", "close_open", "triangle", "two_pulses", "hold_close_open")
ROLES = ("fit", "select", "practice")


def menu(past, proposed):
    """Define all candidates from the same known command prefix and proposal."""
    past, proposed = np.asarray(past), np.asarray(proposed)
    if (past.shape != (HISTORY, 13) or proposed.shape != (H, 13) or H != 12
            or not np.isfinite(past).all() or not np.isfinite(proposed).all()):
        raise ValueError("Supply six past commands and twelve finite proposed commands")
    out = np.repeat(proposed[None], len(LABELS), axis=0).astype(np.float64)
    out[1, :, 12] = np.r_[np.ones(6), np.zeros(6)]
    start = float(np.clip(past[-1, 12], 0., 1.))
    triangle = np.r_[np.arange(1, 7), np.arange(5, -1, -1)] / 6.
    out[2, :, 12] = start + min(.35, 1.-start)*triangle
    out[3, :, 12] = np.tile(np.r_[np.ones(3), np.zeros(3)], 2)
    out[4, :, :12] = past[-1, :12]
    out[4, :, 12] = out[1, :, 12]
    return out


def padded(value, axis=-2):
    a = np.asarray(value)
    axis %= a.ndim
    if a.shape[axis] > K:
        raise ValueError("Object count exceeds the predictor interface")
    shape = list(a.shape)
    shape[axis] = K
    out = np.zeros(shape, dtype=a.dtype)
    ix = [slice(None)]*a.ndim
    ix[axis] = slice(0, a.shape[axis])
    out[tuple(ix)] = a
    return out


def array_hash(value):
    a = np.ascontiguousarray(value)
    return hashlib.sha256(a.tobytes()).hexdigest()


def execute(env, commands, pads, geometry, bodies, ref):
    """Record all twelve responses and the complete integration-state endpoints."""
    hand, obj, touch, condition, success = [], [], [], [], []
    q, v = [env.data.qpos.copy()], [env.data.qvel.copy()]
    checked = 0
    for row in commands:
        obs = env.step(row[:12], float(row[12]))
        h, x = sensors(env, obs, bodies)
        z, n = contacts(env, pads, geometry)
        hand.append(h); obj.append(x); touch.append(z)
        condition.append(bool(env.task.condition(env.data, obs.grip)))
        success.append(bool(obs.status.success))
        q.append(env.data.qpos.copy()); v.append(env.data.qvel.copy())
        checked += n
    flags = np.asarray((obs.status.success, obs.status.failed, env.arm.ik_misses > ref[3],
                        env.arm.bad_rows > ref[4], condition[-1]), dtype=bool)
    return dict(hand=np.asarray(hand), obj=np.asarray(obj), touch=np.asarray(touch),
                conditions=np.asarray(condition), success=np.asarray(success), flags=flags,
                qpos=np.asarray(q), qvel=np.asarray(v)), checked


def evaluate(env, src, panel):
    """Replay the nominal prefix, then reset the exact same state for each trial."""
    meta, original, ticks, reference = source_history(src)
    assert meta["role"] in ROLES and TICK in ticks and len(original) >= TICK+H
    commands = np.asarray(original, dtype=np.float64)
    assert commands.ndim == 2 and commands.shape[1] == 13 and np.isfinite(commands).all()
    with np.load(panel, allow_pickle=False) as z:
        assert (str(z["source"]), str(z["task"]), int(z["scene"])) == (sha(src), meta["task"], meta["scene"])
        assert tuple(z["settings"]) == LEVELS and tuple(z["menu"]) == CONTACT_LABELS
        assert int(z["tick"][0]) == TICK
        prior = {k: z[k][0] for k in ("past", "prior_hand", "prior_obj", "requested", "touch0", "already")}
        baseline = {k: z[k][0, 0, 0] for k in ("hand", "obj", "touch", "flags")}
        size_panel = z["size"]
    past, proposed = commands[TICK-HISTORY:TICK], commands[TICK:TICK+H]
    for actual, wanted in ((past, prior["past"]), (proposed, prior["requested"][0])):
        np.testing.assert_array_equal(actual.astype(wanted.dtype), wanted)
    requested = menu(past, proposed)
    obs = env.reset(meta["scene"])
    assert env.prompt == meta["prompt"] and env.task.name == meta["task"]
    names = names_for(env)
    assert 0 < len(names) <= K
    bodies = [env.model.body(name).id for name in names]
    geometry = {env.model.geom(name).id: i for i, name in enumerate(names)}
    pads = {int(g): (1 if "left" in name else 2) for g, name in env.task._pad_ids.items()}
    ids = sorted(pads)
    assert len(ids) == 4 and min(env.model.geom_priority[ids]) > max(env.model.geom_priority[list(geometry)])
    invariant = {k: np.asarray(getattr(env.model, k)).copy() for k in
                 ("body_mass", "body_inertia", "geom_friction")}
    size = env.model.geom_size[list(geometry)].copy()
    np.testing.assert_array_equal(size, size_panel)
    h, x, z = [], [], []
    start = None
    for tick in range(TICK+H+1):
        np.testing.assert_array_equal(env.data.qpos, reference[0][tick])
        np.testing.assert_array_equal(env.data.qvel, reference[1][tick])
        hi, xi = sensors(env, obs, bodies)
        zi, _ = contacts(env, pads, geometry)
        h.append(hi); x.append(xi); z.append(zi)
        if tick == TICK:
            start = snapshot(env)
            already = bool(obs.status.success)
        if tick < TICK+H:
            obs = env.step(commands[tick, :12], float(commands[tick, 12]))
    h, x, z = np.asarray(h), np.asarray(x), np.asarray(z)
    for actual, wanted in ((h[TICK-HISTORY:TICK+1], prior["prior_hand"]),
                           (x[TICK-HISTORY:TICK+1], prior["prior_obj"]), (z[TICK], prior["touch0"])):
        np.testing.assert_array_equal(actual.astype(wanted.dtype), wanted)
    assert already == bool(prior["already"])
    start_digest = array_hash(start[0][0])
    rows, delivered, start_shas = [], [], []
    checked = 0
    for delay in DELAYS:
        for rates in REGIMES:
            for request in requested:
                reset_branch(env, start)
                np.testing.assert_array_equal(initial_state(env), start[0][0])
                np.testing.assert_array_equal(env.data.qpos, reference[0][TICK])
                np.testing.assert_array_equal(env.data.qvel, reference[1][TICK])
                start_shas.append(array_hash(initial_state(env)))
                for key, value in invariant.items():
                    np.testing.assert_array_equal(getattr(env.model, key), value)
                actual = transmit(past, request, delay, rates)
                result, n = execute(env, actual, pads, geometry, bodies, start[0])
                assert not result["flags"][3]
                rows.append(result); delivered.append(actual); checked += n
    shape = (len(DELAYS), len(REGIMES), len(LABELS))
    data = {k: np.stack([r[k] for r in rows]).reshape(*shape, *rows[0][k].shape) for k in rows[0]}
    data["executed"] = np.stack(delivered).reshape(*shape, H, 13)
    data["start_sha"] = np.asarray(start_shas).reshape(shape)
    assert (data["start_sha"] == start_digest).all()
    # The native actuator clips original closure commands to [0,1].
    nominal = proposed.copy(); nominal[:, 12] = nominal[:, 12].clip(0., 1.)
    np.testing.assert_array_equal(data["executed"][0, 0, 0], nominal)
    for key, value in (("hand", h), ("obj", x), ("touch", z)):
        np.testing.assert_array_equal(data[key][0, 0, 0], value[TICK+1:TICK+H+1])
    for key, wanted in baseline.items():
        np.testing.assert_array_equal(data[key][0, 0, 0].astype(wanted.dtype), wanted)
    for key, ref in zip(("qpos", "qvel"), reference, strict=True):
        np.testing.assert_array_equal(data[key][0, 0, 0], ref[TICK:TICK+H+1])
    # A second native replay detects contamination from the intervening trials.
    reset_branch(env, start)
    again, n = execute(env, nominal, pads, geometry, bodies, start[0])
    checked += n
    for key, value in again.items():
        np.testing.assert_array_equal(data[key][0, 0, 0], value)
    for key, value in invariant.items():
        np.testing.assert_array_equal(getattr(env.model, key), value)
    data["obj"] = padded(data["obj"])
    data["touch"] = padded(data["touch"], -1)
    data.update(past=past, requested=requested, prior_hand=h[TICK-HISTORY:TICK+1],
                prior_obj=padded(x[TICK-HISTORY:TICK+1]), size=padded(size),
                mask=np.arange(K) < len(names), touch0=padded(z[TICK], -1),
                start_state=start[0][0], model_body_mass=invariant["body_mass"],
                model_body_inertia=invariant["body_inertia"], nominal_pad=invariant["geom_friction"][ids])
    info = dict(task=meta["task"], scene=meta["scene"], role=meta["role"], prompt=meta["prompt"],
                objects=names, tick=TICK, source=sha(src), panel=sha(panel), verified=True,
                start_sha=start_digest, initial_contact=bool(z[TICK].any()), already=already,
                initial_nearest_mm=float(1000*np.linalg.norm(x[TICK]-h[TICK, 4:7], axis=1).min()),
                initial_pinch_z=float(h[TICK, 6]), checked=checked,
                source_clipped_rows=int(((proposed[:, 12] < 0.) | (proposed[:, 12] > 1.)).sum()),
                model_sha={k: array_hash(v) for k, v in invariant.items()})
    validate(data)
    return info, data


def validate(data):
    shape = (len(DELAYS), len(REGIMES), len(LABELS))
    shapes = dict(past=(HISTORY, 13), requested=(len(LABELS), H, 13),
                  executed=(*shape, H, 13), prior_hand=(HISTORY+1, 11),
                  prior_obj=(HISTORY+1, K, 3), size=(K, 3), mask=(K,), touch0=(K,),
                  hand=(*shape, H, 11), obj=(*shape, H, K, 3), touch=(*shape, H, K),
                  conditions=(*shape, H), success=(*shape, H), flags=(*shape, 5), start_sha=shape)
    for key, expected in shapes.items():
        assert data[key].shape == expected, (key, data[key].shape, expected)
    assert data["past"].dtype == data["requested"].dtype == data["executed"].dtype == np.float64
    for value in data.values():
        if value.dtype.kind == "f":
            assert np.isfinite(value).all()
    for i, delay in enumerate(DELAYS):
        for j, rates in enumerate(REGIMES):
            for a, request in enumerate(data["requested"]):
                np.testing.assert_array_equal(data["executed"][i, j, a], transmit(data["past"], request, delay, rates))
    assert (data["start_sha"] == array_hash(data["start_state"])).all()
    for key in ("qpos", "qvel"):
        assert data[key].shape[:4] == (*shape, H+1)
        np.testing.assert_array_equal(data[key][..., 0, :], np.broadcast_to(data[key][0, 0, 0, 0], data[key][..., 0, :].shape))


def versions():
    names = ("opening_probe.py", "drive_response.py", "collect_response.py", "contact_panel.py",
             "contact_scenes.py", "local_branches.py", "grip_replay.py", "response_design.py",
             "praxis_factorial.py", "loop_plan.py", "critic_rollouts.py")
    return {name: sha(Path(__file__).with_name(name)) for name in names}


def jobs(runs, roles=ROLES, part=0, total=1):
    roles = sorted(set(roles))
    if not roles or not set(roles) <= set(ROLES) or total < 1 or not 0 <= part < total:
        raise ValueError("Choose fitting, selection or practice roles and a valid shard")
    source = runs/"contact-scenes-v1"
    src = json.loads((source/"complete.json").read_text())
    assert src["settings"] == SETTINGS_SHA
    rows = [r for r in src["rows"] if r["role"] in roles]
    desired = {(r, t, s) for r, t, s in plan() if r in roles}
    assert len(rows) == len(desired) and {(r["role"], r["task"], r["scene"]) for r in rows} == desired
    rows.sort(key=lambda r: (r["role"], r["task"], r["scene"]))
    panels, digests = {}, {}
    for group in dict.fromkeys("practice" if r == "practice" else "fit" for r in roles):
        path = runs/f"contact-{group}-v1"
        info = json.loads((path/"complete.json").read_text())
        assert info["settings"] == SETTINGS_SHA and info["paths"] == sha(source/"complete.json")
        assert info["training"] and set(info["roles"]) == ({"practice"} if group == "practice" else {"fit", "select"})
        assert info["program"] == sha(Path(__file__).with_name("contact_panel.py"))
        index = {r["file"]: r for r in info["rows"]}
        assert len(index) == len(info["rows"])
        panels[group] = (path, index)
        digests[path.name] = sha(path/"complete.json")
    assigned = []
    for row in rows[part::total]:
        assert row["file"] == filename(row["role"], row["task"], row["scene"])
        folder, index = panels["practice" if row["role"] == "practice" else "fit"]
        item = index[row["file"]]
        assert sha(source/row["file"]) == row["sha"] and sha(folder/row["file"]) == item["sha"]
        assigned.append(dict(row, panel=folder.name, panel_sha=item["sha"]))
    protocol = dict(format="common-opening-probe-v1", source=sha(source/"complete.json"), panels=digests,
                    settings=SETTINGS_SHA, roles=roles, part=part, total=total, assigned_count=len(rows),
                    tick=TICK, horizon=H, labels=list(LABELS), delays=list(DELAYS),
                    regimes=[list(r) for r in REGIMES], friction_multiplier=1.,
                    axes=["delay", "rates", "probe", "post_action_tick"],
                    hand_fields=["wrist_x", "wrist_y", "wrist_z", "measured_closure",
                                 "pinch_x", "pinch_y", "pinch_z", "qw", "qx", "qy", "qz"],
                    position_unit="metres", priming="clipped last actual prefix command", version=versions())
    return assigned, protocol


def worker(job):
    from praxis_sim.config import SimConfig, from_dict
    from praxis_sim.env import SimEnv
    cfg, runs, dest, entry, protocol = job
    config = from_dict(SimConfig, cfg)
    config.task.name = entry["task"]
    config.scene.assets_dir = os.environ["PRAXIS_SIM_CACHE"]
    spec = config.env_config(); spec.render = False
    path = dest/entry["file"]
    with SimEnv(spec) as env:
        meta, data = evaluate(env, runs/"contact-scenes-v1"/entry["file"], runs/entry["panel"]/entry["file"])
    assert (meta["role"], meta["task"], meta["scene"], meta["source"], meta["panel"]) == (
        entry["role"], entry["task"], entry["scene"], entry["sha"], entry["panel_sha"])
    meta["protocol"] = protocol
    save_rollout(path, meta, data)
    return record(path, entry, protocol)


def record(path, entry, protocol):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["metadata"]))
        data = {k: z[k] for k in z.files if k != "metadata"}
    validate(data)
    assert meta["verified"] and meta["protocol"] == protocol
    assert (meta["role"], meta["task"], meta["scene"], meta["source"], meta["panel"]) == (
        entry["role"], entry["task"], entry["scene"], entry["sha"], entry["panel_sha"])
    return dict(file=path.name, sha=sha(path), task=meta["task"], scene=meta["scene"], role=meta["role"],
                checked=meta["checked"], initial_contact=meta["initial_contact"],
                contact_branches=int(data["touch"].any(axis=(-1, -2)).sum()),
                ik_branches=int(data["flags"][..., 2].sum()))


def run(settings, runs, dest, roles=ROLES, workers=4, part=0, total=1):
    if not __debug__:
        raise RuntimeError("Replay checks require Python assertions")
    assert not os.environ.get("SLURM_JOB_GPUS") and sha(settings) == SETTINGS_SHA
    assert 0 < workers <= int(os.environ.get("SLURM_CPUS_PER_TASK", workers))
    entries, protocol = jobs(runs, roles, part, total)
    cfg = json.loads(settings.read_text())["config"]
    with output_lock(dest):
        planned = dict(protocol=protocol, assigned=entries)
        if (dest/"plan.json").exists():
            assert json.loads((dest/"plan.json").read_text()) == planned
        else:
            write_json(dest/"plan.json", planned)
        pending = [(cfg, runs, dest, e, protocol) for e in entries if not (dest/e["file"]).exists()]
        for entry in entries:
            if (dest/entry["file"]).exists():
                record(dest/entry["file"], entry, protocol)
        if workers == 1:
            for job in pending:
                worker(job)
        elif pending:
            with ProcessPoolExecutor(max_workers=min(workers, len(pending))) as pool:
                for row in pool.map(worker, pending):
                    print("Completed", row["scene"], row["task"], flush=True)
        rows = [record(dest/e["file"], e, protocol) for e in entries]
        result = dict(protocol=protocol, rows=rows, verified=True, scenes=len(rows),
                      trials=len(rows)*len(DELAYS)*len(REGIMES)*len(LABELS), job=os.environ.get("SLURM_JOB_ID"))
        if (dest/"complete.json").exists():
            old = json.loads((dest/"complete.json").read_text())
            assert {k: v for k, v in old.items() if k != "job"} == {k: v for k, v in result.items() if k != "job"}
        else:
            write_json(dest/"complete.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("settings", "runs", "dest"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--roles", nargs="+", choices=ROLES, default=list(ROLES))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--total", type=int, default=1)
    run(**vars(parser.parse_args()))
