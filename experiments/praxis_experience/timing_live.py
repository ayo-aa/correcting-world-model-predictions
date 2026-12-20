"""One finger-timing choice, persistent hidden arm lag, then local lag feedback.

Original requests, issued finger edits and physically delayed poses are stored
separately. A single estimator reads the first twelve actual pinch observations.
Its result determines later finger timing while frozen Praxis replans normally.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from closed_loop import frame, initial_hash
from collect_response import contacts, names_for, sensors, sha, SETTINGS_SHA
from contact_replan import seed_memo
from critic_rollouts import (output_lock, save_rollout, select_rows, setup,
                             task_description, write_json)
from placement_loop import cached_call
from response_design import HISTORY, HORIZON as H

CONDITIONS = {"ordinary": (0, 1.), "d2-low": (2, .35), "d2-high": (2, 1.6),
              "d4-low": (4, .35), "d4-high": (4, 1.6), "d1": (1, 1.), "d3": (3, 1.)}
DEFAULT_CONDITIONS = ("ordinary", "d2-low", "d2-high", "d4-low", "d4-high")


def estimate_lag(original, hand, trigger):
    """CPU float32 equivalent of compare_feedback.lag_fit, with saved errors.

    Commands t-6..t+11 and hand states t..t+12 are the complete information set.
    No physical-setting label, future command or later observation is read.
    """
    if trigger < HISTORY or len(original) < trigger+H or len(hand) < trigger+H+1:
        raise ValueError("The first twelve executed observations are required")
    commands = torch.as_tensor(np.asarray(original[trigger-HISTORY:trigger+H]), dtype=torch.float32)
    h = torch.as_tensor(np.asarray(hand[trigger:trigger+H+1]), dtype=torch.float32)
    assert commands.shape == (HISTORY+H, 13) and h.shape == (H+1, 11)
    measured = ((h[1:, 4:7]-h[0, 4:7])*20.)/20.
    error = torch.stack([((commands[HISTORY-d:HISTORY-d+H, :3]-h[0, :3]-measured)**2).mean()
                         for d in range(5)])
    assert torch.isfinite(error).all()
    return dict(lag=int(error.argmin()), errors=error.tolist(), observations=H,
                observed_through_tick=trigger+H)


def streams(original, tick, trigger, delay, offset, estimate):
    """Produce issued and physical rows using the original command clock."""
    if not 0 <= delay <= 4 or not 0 <= offset <= 4 or len(original) <= tick:
        raise ValueError("Invalid command history or timing offset")
    native = np.asarray(original[tick])
    assert native.shape == (13,) and np.isfinite(native).all()
    sent = native.copy()
    finger = 0
    physical_delay = 0
    if tick >= trigger:
        physical_delay = delay
        if tick < trigger+H:
            finger = offset
        else:
            if estimate is None or estimate["observed_through_tick"] != trigger+H:
                raise ValueError("Later commands require the completed first-window estimate")
            finger = estimate["lag"]
        assert 0 <= finger <= 4 and tick >= max(delay, finger)
        sent[12] = original[tick-finger][12]
    delivered = sent.copy()
    delivered[:12] = original[tick-physical_delay][:12]
    return sent, delivered, finger, physical_delay


def episode(sim, scene, trigger, delay, mu, offset, pipe, memo, protocol, role, source):
    """Execute one branch, including fresh camera-conditioned native calls."""
    from praxis.sim.loop import FrameCheck, History
    start_time = time.monotonic()
    obs = sim.reset(scene)
    names = names_for(sim)
    bodies = [sim.model.body(name).id for name in names]
    geom = {sim.model.geom(name).id: i for i, name in enumerate(names)}
    pads = {int(g): (1 if "left" in name else 2) for g, name in sim.task._pad_ids.items()}
    fingers = sorted(pads)
    baseline = sim.model.geom_friction[fingers, 0].copy()
    initial = initial_hash(sim)
    seed = 1000*scene
    session = pipe.session(prompt=sim.prompt, seed=seed, control_mode="droid_impedance",
                           max_context_chunks=1, exec_horizon=24, skip_last_video=True)
    session.overlap_expert = session.pair_cfg = False
    history, integrity = History(), FrameCheck()
    history.push(obs)
    integrity(obs)
    logs = {k: [] for k in ("original", "issued", "physical", "hand", "position", "conditions",
                           "touch", "qpos", "qvel", "images", "latent", "prefix", "steps",
                           "finger_offset", "arm_delay", "changes", "timing")}
    def observe():
        hand, positions = sensors(sim, obs, bodies)
        touch, count = contacts(sim, pads, geom)
        logs["hand"].append(hand)
        logs["position"].append(positions)
        logs["conditions"].append(bool(sim.task.condition(sim.data, obs.grip)))
        logs["touch"].append(touch)
        logs["qpos"].append(sim.data.qpos.copy())
        logs["qvel"].append(sim.data.qvel.copy())
        return count
    observe()
    finish = sim.max_ticks
    hit = retained = estimate = None
    first_change = None
    checked = 0
    prefix = ""
    try:
        while obs.tick < finish:
            call = len(logs["prefix"])
            begin = time.monotonic()
            first = obs.tick
            logs["images"].append(frame(history.latest))
            prefix, latent, requests, depth, cached = cached_call(
                session, history.obs_dict(), seed+call, prefix, memo)
            assert depth == min(call, 1) and len(requests) == (24 if call else 21)
            logs["prefix"].append(prefix)
            logs["latent"].append(latent)
            middle = time.monotonic()
            for native in requests:
                if obs.tick >= finish:
                    break
                tick = obs.tick
                assert tick == len(logs["original"])
                if tick == trigger:
                    sim.model.geom_friction[fingers, 0] = baseline*mu
                if tick == trigger+H:
                    assert estimate is None
                    estimate = estimate_lag(logs["original"], logs["hand"], trigger)
                logs["original"].append(native.copy())
                sent, delivered, k, d = streams(logs["original"], tick, trigger, delay, offset, estimate)
                changed = not np.array_equal(native, sent)
                if changed and first_change is None:
                    first_change = tick
                logs["issued"].append(sent)
                logs["physical"].append(delivered)
                logs["finger_offset"].append(k)
                logs["arm_delay"].append(d)
                logs["changes"].append(changed)
                obs = sim.step(delivered[:12], float(delivered[12]))
                integrity(obs)
                history.push(obs)
                checked += observe()
                assert obs.tick == len(logs["original"])
                if hit is None and obs.status.success:
                    hit = obs.tick
                    finish = min(finish, hit+15)
                if hit is not None and obs.tick == hit+15:
                    retained = logs["conditions"][-1]
            logs["steps"].append((first, obs.tick-first, depth, seed+call))
            logs["timing"].append((middle-begin, time.monotonic()-middle, int(cached)))
            assert not integrity.bad_ticks
    finally:
        sim.model.geom_friction[fingers, 0] = baseline
    assert len(logs["original"]) >= trigger+H
    if estimate is None:
        estimate = estimate_lag(logs["original"], logs["hand"], trigger)
    summary = sim.summary()
    assert summary["success"] == (hit is not None) and summary["ticks"] == obs.tick == finish
    assert not summary["bad_rows"] and (hit is None or hit > trigger)
    for key in ("hand", "position", "original", "issued", "physical", "qpos", "qvel"):
        assert np.isfinite(np.asarray(logs[key])).all()
    meta = dict(protocol=protocol, task=sim.task.name, prompt=sim.prompt,
                goal=asdict(task_description(sim, names)), scene=scene, seed=seed, initial=initial,
                role=role, source=source, shift=trigger, delay=delay, mu=mu, offset=offset,
                estimate=estimate, estimator_calls=1, deadline=sim.max_ticks, retained=retained,
                summary=summary, contact_checks=checked, first_change=first_change,
                duration=time.monotonic()-start_time, job=os.environ.get("SLURM_JOB_ID"),
                platform=torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU")
    return meta, {key: np.asarray(value) for key, value in logs.items()}


def check(meta, data, parent, original, trigger, delay, mu, offset):
    assert (meta["scene"], meta["task"], meta["prompt"], meta["seed"], meta["initial"], meta["role"]) == (
        parent["scene"], parent["task"], parent["prompt"], parent["seed"], parent["initial"], parent["role"])
    assert (meta["shift"], meta["delay"], meta["mu"], meta["offset"]) == (trigger, delay, mu, offset)
    length = len(data["original"])
    assert length >= trigger+H
    np.testing.assert_array_equal(data["original"][:trigger+H], original["original"][:trigger+H])
    for name in ("qpos", "qvel"):
        assert len(data[name]) == length+1
        np.testing.assert_array_equal(data[name][:trigger+1], original[name][:trigger+1])
    calls = 2+(trigger-21)//24
    for name in ("images", "latent"):
        np.testing.assert_array_equal(data[name][:calls], original[name][:calls])
    estimated = estimate_lag(data["original"], data["hand"], trigger)
    assert meta["estimate"] == estimated and meta["estimator_calls"] == 1
    assert all(len(data[key]) == length for key in ("issued", "physical", "finger_offset", "arm_delay", "changes"))
    assert all(len(data[key]) == length+1 for key in ("hand", "position", "touch", "conditions"))
    for tick in range(length):
        sent, physical, k, d = streams(data["original"], tick, trigger, delay, offset, estimated)
        np.testing.assert_array_equal(data["issued"][tick], sent)
        np.testing.assert_array_equal(data["physical"][tick], physical)
        assert (data["finger_offset"][tick], data["arm_delay"][tick]) == (k, d)
        assert bool(data["changes"][tick]) == (not np.array_equal(sent, data["original"][tick]))
    changed = np.flatnonzero(data["changes"])
    assert meta["first_change"] == (int(changed[0]) if len(changed) else None)
    assert meta["summary"]["ticks"] == length and not meta["summary"]["bad_rows"]
    first = 0
    assert len(data["steps"]) == len(data["images"]) == len(data["latent"]) == len(data["prefix"])
    for i, (tick, count, depth, seed) in enumerate(data["steps"]):
        assert (tick, depth, seed) == (first, min(i, 1), meta["seed"]+i)
        assert 0 < count <= (21 if i == 0 else 24)
        if i < len(data["steps"])-1:
            assert count == (21 if i == 0 else 24)
        first += count
    assert first == length
    hit = meta["summary"]["success_tick"]
    assert meta["summary"]["success"] == (hit is not None)
    assert hit is None or trigger < hit <= meta["deadline"]
    assert length == min(meta["deadline"], hit+15 if hit is not None else meta["deadline"])
    available = hit is not None and hit+15 <= length
    retained = bool(data["conditions"][hit+15]) if available else None
    assert meta["retained"] == retained and len(data["conditions"]) == length+1
    return dict(delay=delay, mu=mu, offset=offset, estimate=estimated["lag"],
                success=hit is not None, hit=hit, retained=retained,
                continuous_retention=bool(data["conditions"][hit:hit+16].all()) if available else None,
                late_success=bool(hit is not None and not available), steps=length,
                contact_checks=meta["contact_checks"])


def versions():
    files = ("timing_live.py", "critic_rollouts.py", "contact_replan.py", "contact_tape.py",
             "contact_panel.py", "placement_loop.py", "placement_control.py", "placement_goal.py",
             "closed_loop.py", "collect_response.py", "compare_feedback.py", "response_design.py",
             "praxis_device.py", "cpu_praxis.py")
    return {name: sha(Path(__file__).with_name(name)) for name in files}


def allocation(source, panel, roles, conditions, offsets, part=0, total=1,
               scenes=None, tasks=None, limit=None):
    rows, parent = select_rows(source, panel, roles)
    if total < 1 or not 0 <= part < total or (limit is not None and limit < 1):
        raise ValueError("Invalid allocation bounds")
    if not conditions or len(set(conditions)) != len(conditions) or any(c not in CONDITIONS for c in conditions):
        raise ValueError("Choose distinct supported physical conditions")
    if not offsets or len(set(offsets)) != len(offsets) or any(c not in range(5) for c in offsets):
        raise ValueError("Choose distinct finger offsets in 0..4")
    if scenes is not None:
        assert set(scenes) <= {r["scene"] for r in rows}
        rows = [r for r in rows if r["scene"] in scenes]
    if tasks is not None:
        assert set(tasks) <= {r["task"] for r in rows}
        rows = [r for r in rows if r["task"] in tasks]
    if limit is not None:
        rows = rows[:limit]
    if not rows:
        raise ValueError("The requested allocation is empty")
    cells = [(name, *CONDITIONS[name], c) for name in conditions for c in sorted(offsets)]
    protocol = dict(format="timing-live-first-window-v1", source=parent["source"], panel=parent["panel"],
                    settings=SETTINGS_SHA, roles=sorted(set(roles)), part=part, total=total,
                    scenes=None if scenes is None else sorted(set(scenes)),
                    tasks=None if tasks is None else sorted(set(tasks)), limit=limit,
                    assigned_count=len(rows), conditions=list(conditions), offsets=sorted(offsets),
                    cells=[list(cell) for cell in cells], version=versions())
    return rows[part::total], protocol


def filename(scene, condition, offset):
    return f"{scene}-{condition}-c{offset}.npz"


def run(root, source, panel, output, roles=("test",), conditions=DEFAULT_CONDITIONS,
        offsets=(0, 1, 2, 3, 4), part=0, total=1, scenes=None, tasks=None, limit=None, wall_seconds=None):
    import cpu_praxis as cpu
    import praxis_device as device
    from praxis_sim import gl
    from placement_loop import environment
    assigned, spec = allocation(source, panel, roles, conditions, offsets, part, total, scenes, tasks, limit)
    protocol = json.dumps(spec, sort_keys=True)
    settings = root/"runs/option-b-capture-v2/settings.json"
    assert sha(settings) == SETTINGS_SHA
    cfg = json.loads(settings.read_text())["config"]
    end = float(os.environ.get("SLURM_JOB_END_TIME", "inf"))-75
    if wall_seconds is not None:
        assert wall_seconds > 0
        end = min(end, time.time()+wall_seconds)
    with output_lock(output):
        plan = dict(protocol=spec, assigned=assigned)
        if (output/"plan.json").exists():
            assert json.loads((output/"plan.json").read_text()) == plan
        else:
            write_json(output/"plan.json", plan)
        if (output/"complete.json").exists():
            prior = json.loads((output/"complete.json").read_text())
            assert prior["protocol"] == protocol and len(prior["rows"]) == len(assigned)
            for row, entry in zip(prior["rows"], assigned, strict=True):
                assert (row["source"], row["scene"], row["role"]) == (entry["file"], entry["scene"], entry["role"])
                assert len(row["paths"]) == (0 if row["tick"] is None else len(spec["cells"]))
                assert all(sha(output/p["file"]) == p["sha"] for p in row["paths"])
            return prior
        torch.set_num_threads(1)
        torch.manual_seed(81792)
        device.verify()
        gl.prepare(backend="egl", cache_dir=Path(os.environ["XDG_CACHE_HOME"]))
        rows = []
        with torch.inference_mode():
            pipe, _ = device.load(root) if assigned else (None, None)
            for entry in assigned:
                parent, original, trigger = setup(source, panel, entry)
                row = dict(task=entry["task"], scene=entry["scene"], role=entry["role"],
                           source=entry["file"], tick=trigger, paths=[])
                rows.append(row)
                if trigger is None:
                    continue
                memo = seed_memo(original, trigger)
                with environment(cfg, entry["task"]) as sim:
                    for condition, delay, mu, offset in spec["cells"]:
                        file = output/filename(entry["scene"], condition, offset)
                        if file.exists():
                            with np.load(file, allow_pickle=False) as z:
                                meta = json.loads(str(z["metadata"]))
                                data = {k: z[k] for k in z.files if k != "metadata"}
                        else:
                            if time.time() >= end:
                                write_json(output/"progress.json", dict(protocol=protocol, rows=rows, paused=True))
                                cpu.log("Paused", file.name)
                                return None
                            assert shutil.disk_usage(output).free > 10*1024**3
                            meta, data = episode(sim, entry["scene"], trigger, delay, mu, offset,
                                                 pipe, memo, protocol, entry["role"], entry["file"])
                            check(meta, data, parent, original, trigger, delay, mu, offset)
                            save_rollout(file, meta, data)
                        assert meta["protocol"] == protocol
                        result = check(meta, data, parent, original, trigger, delay, mu, offset)
                        row["paths"].append(dict(result, condition=condition, file=file.name, sha=sha(file)))
                        cpu.log("Complete", entry["scene"], condition, offset, result["estimate"], result["hit"])
                        write_json(output/"progress.json", dict(protocol=protocol, rows=rows, paused=False))
        result = dict(protocol=protocol, rows=rows, job=os.environ.get("SLURM_JOB_ID"))
        write_json(output/"complete.json", result)
        (output/"progress.json").unlink(missing_ok=True)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--panel", type=Path)
    parser.add_argument("--roles", nargs="+", default=["test"])
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(DEFAULT_CONDITIONS))
    parser.add_argument("--offsets", nargs="+", type=int, choices=range(5), default=list(range(5)))
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--total", type=int, default=1)
    parser.add_argument("--scenes", nargs="+", type=int)
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--wall-seconds", type=float)
    args = parser.parse_args()
    args.source = args.source or args.root/"runs/contact-scenes-v1"
    args.panel = args.panel or args.root/"runs/contact-test-v1"
    raise SystemExit(0 if run(**vars(args)) is not None else 75)
