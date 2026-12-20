"""Collect the first timing choice and one observed correction on recorded commands.

The row index gives the hidden arm delay and the column index gives the initial
finger offset. Tick one follows the first delivered command. At tick twelve the
controller measures lag and sets the finger timing for the rest of the tape.
The source episode fixes the same terminal horizon for all 25 branches.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

import timing_live as live
import timing_replay as replay
from response_design import HISTORY, HORIZON as H, MAX_OBJECTS
from timing_replay import DELAYS, CORRECTIONS, HERE, SETTINGS_SHA, require, sha

WINDOW = 3 * H
SURFACES = {.35: "low", 1.: "base", 1.6: "high"}
FORMAT = "timing-window-v1"
INPUTS = ("past", "requested", "prior_hand", "prior_obj", "touch0", "size")


def _outcome(hit, conditions):
    """Count relative ticks from one and track retention through fifteen more ticks."""
    require(hit == -1 or 1 <= hit <= len(conditions), "Invalid relative success tick.")
    available = hit > 0 and hit + 15 <= len(conditions)
    return dict(hits=np.int32(hit), success=hit > 0, success12=0 < hit <= H, success24=0 < hit <= 2 * H,
                retained=np.int8(conditions[hit + 14] if available else -1),
                continuous_retention=np.int8(conditions[hit - 1:hit + 15].all() if available else -1),
                late_success=hit > 0 and not available, final_condition=bool(conditions[-1]))


def _verify_clocks(original, first, delay, offset, estimate, delivered, fingers):
    ticks = np.arange(first, len(original))
    expected = np.where(ticks < first + H, offset, estimate["lag"])
    np.testing.assert_array_equal(fingers, expected)
    np.testing.assert_array_equal(delivered[:, :12], original[ticks - delay, :12])
    np.testing.assert_array_equal(delivered[:, 12], original[ticks - expected, 12])


def _parity(fixed, delay, offset, estimate, hit, hand, obj, ref, first):
    """Compare every prefix and every unchanged continuation with the earlier experiment."""
    matched = offset == estimate["lag"]
    old_hit = fixed["hits"][delay][offset]
    require((0 < hit <= H) == fixed["success12"][delay][offset],
            "The first twelve ticks disagree with the fixed timing replay.")
    if matched or 0 < hit <= H:
        require(hit == old_hit, "The first success tick differs from the fixed timing replay.")
    for window in (H, 2 * H) if matched else (H,):
        actual = replay.displacement(hand, obj, ref[0][first + 1:], ref[1][first + 1:], window)
        expected = [fixed[f"{key}_mm{window}"][delay][offset] for key in ("hand", "object")]
        np.testing.assert_allclose(actual, expected, rtol=1.e-12, atol=1.e-12,
                                   err_msg=f"Fixed replay differs at {window} ticks for {delay}, {offset}.")
    return matched


def _branch(env, record, first, u, q, v, ref, pads, geometry, bodies, friction, delay, offset, fixed):
    replay.reset_branch(env, record)
    require(np.array_equal(env.data.qpos, q[first]) and np.array_equal(env.data.qvel, v[first]),
            "The restored state differs from the decision point.")
    remaining = len(u) - first
    n = min(remaining, WINDOW)
    hand = np.zeros((WINDOW, 11), dtype=np.float64)
    obj = np.zeros((WINDOW, len(bodies), 3), dtype=np.float64)
    touch = np.zeros((WINDOW, len(bodies)), dtype=np.uint8)
    conditions = np.empty(remaining, dtype=bool)
    delivered = np.empty_like(u[first:])
    fingers = np.empty(remaining, dtype=np.int8)
    estimate = None
    hit, checks = -1, 0
    nominal = friction == 1. and delay == offset == 0
    for i, tick in enumerate(range(first, len(u))):
        if i == H:
            # A restored simulator refreshes its kinematics on its next step.
            # Use the verified original measurements through the trigger.
            history = np.concatenate((ref[0][:first + 1], hand[:H]))
            estimate = live.estimate_lag(u[:tick], history, first)
            require(estimate["observed_through_tick"] == tick and estimate["observations"] == H
                    and estimate["lag"] in DELAYS, "Invalid first-window lag estimate.")
            nominal = nominal and estimate["lag"] == 0
        sent, physical, finger, arm = live.streams(u, tick, first, delay, offset, estimate)
        require(arm == delay and np.array_equal(sent[:12], u[tick, :12]) and sent[12] == physical[12],
                "The timing controller changed the native arm request or delivered a different grip.")
        delivered[i], fingers[i] = physical, finger
        obs = env.step(physical[:12], float(physical[12]))
        require(obs.tick == tick + 1, "The simulator clock differs from the delivered command clock.")
        code, count = replay.contacts(env, pads, geometry)
        checks += count
        conditions[i] = env.task.condition(env.data, obs.grip)
        if hit == -1 and obs.status.success:
            hit = i + 1
        if nominal or i < n:
            h, p = replay.sensors(env, obs, bodies)
            if i < n:
                hand[i], obj[i], touch[i] = h, p, code
            if nominal:
                replay._match_state(env, obs, tick + 1, q, v)
                for actual, expected in zip((h, p, code, obs.status.success), ref, strict=True):
                    np.testing.assert_array_equal(actual, expected[tick + 1])
    require(estimate is not None and env.arm.bad_rows == record[0][4],
            "The timing window is incomplete or the simulator rejected commands.")
    require(env.task.status.success_tick == (None if hit == -1 else first + hit),
            "The task latch and observed first success disagree.")
    _verify_clocks(u, first, delay, offset, estimate, delivered, fingers)
    matched = _parity(fixed, delay, offset, estimate, hit, hand, obj, ref, first)
    hand_delta = np.zeros((WINDOW, 7), dtype=np.float32)
    obj_delta = np.zeros_like(obj, dtype=np.float32)
    hand_delta[:n] = hand[:n, :7] - ref[0][first, :7]
    obj_delta[:n] = obj[:n] - ref[1][first]
    predicate = np.zeros(WINDOW, dtype=bool)
    predicate[:n] = conditions[:n]
    physical = np.zeros((WINDOW, 13), dtype=np.float32)
    physical[:n] = delivered[:n]
    return dict(hand=hand.astype("f4"), obj=obj.astype("f4"), touch=touch, physical=physical,
                hand_delta=hand_delta, obj_delta=obj_delta, conditions=predicate,
                conditions_full=conditions, estimate=np.int8(estimate["lag"]),
                errors=np.asarray(estimate["errors"], dtype="f4"), checked=checks,
                matched=matched, **_outcome(hit, conditions))


def evaluate(env, path, panel, friction, fixed):
    """Return the training arrays and provenance for one fully checked layout."""
    require(friction in SURFACES, "Select an archived surface.")
    meta, u, q, v, z = replay._inputs(path, panel)
    first = replay.trigger(z)
    require(first is not None and len(u) - first >= 2 * H, "Expected a trigger and at least 24 observations.")
    remaining = len(u) - first
    index = int(np.searchsorted(z["tick"], first))
    identity = dict(task=meta["task"], scene=meta["scene"], role=meta["role"], file=path.name,
                    source=str(z["source"]), panel=sha(panel), first=first, remaining=remaining,
                    original_steps=len(u))
    require(all(fixed[key] == value for key, value in identity.items()) and fixed["eligible"],
            "The earlier timing replay belongs to a different recording or decision.")
    obs = env.reset(meta["scene"])
    require((env.prompt, env.task.name) == (meta["prompt"], meta["task"]),
            "The simulator loaded a different task or prompt.")
    names = replay.names_for(env)
    bodies = [env.model.body(k).id for k in names]
    geometry = {env.model.geom(k).id: i for i, k in enumerate(names)}
    pads = {int(g): 1 if "left" in name else 2 for g, name in env.task._pad_ids.items()}
    ids = sorted(pads)
    require(len(ids) == 4 and set(pads.values()) == {1, 2} and 0 < len(geometry) == len(names) <= MAX_OBJECTS
            and min(env.model.geom_priority[ids]) > max(env.model.geom_priority[list(geometry)]),
            "The pad priority or object set changed.")
    np.testing.assert_array_equal(env.model.geom_size[list(geometry)], z["size"])
    base = env.model.geom_friction[ids, 0].copy()
    record, ref = replay._reference(env, meta, u, q, v, z, first, obs, pads, geometry, bodies)
    try:
        env.model.geom_friction[ids, 0] = base * friction
        cells = []
        for d in DELAYS:
            for c in CORRECTIONS:
                result = _branch(env, record, first, u, q, v, ref, pads, geometry, bodies, friction, d, c, fixed)
                if d == c == 0:
                    level = replay.LEVELS.index(friction)
                    for key in ("hand", "obj", "touch"):
                        np.testing.assert_array_equal(result[key][:H], z[key][index, level, 0])
                    require(result["conditions"][H - 1] == z["flags"][index, level, 0, 4],
                            "The first twelve task conditions disagree with the panel.")
                    if friction == 1. and result["matched"]:
                        require(env.summary() == meta["summary"], "The nominal summary differs.")
                cells.append(result)
    finally:
        env.model.geom_friction[ids, 0] = base
    data = {}
    for key in cells[0]:
        values = np.stack([item[key] for item in cells])
        data[key] = values.reshape(len(DELAYS), len(CORRECTIONS), *values.shape[1:])
    data.update(**identity, friction=friction, delays=DELAYS, offsets=CORRECTIONS,
                objects=names, size=z["size"].astype("f4"), initial_obj=ref[1][0].astype("f4"),
                initial_hand=ref[0][0].astype("f4"), requested=z["requested"][index, 0],
                valid=np.arange(WINDOW) < remaining, hold_ticks=int(getattr(env.task, "hold_ticks", 1)))
    data["source_file"] = data.pop("file")
    data.update({k: z[k][index] for k in ("prior_hand", "prior_obj", "touch0", "past")})
    require(all(np.isfinite(a).all() for a in data.values() if isinstance(a, np.ndarray)
                and np.issubdtype(a.dtype, np.floating)), "Nonfinite timing measurements.")
    row = dict(**identity, steps=len(cells) * remaining, contacts=int(data["checked"].sum()),
               matching_continuations=int(data["matched"].sum()),
               exact_diagonal=int(np.trace(data["matched"])), valid_ticks=int(data["valid"].sum()))
    return data, row


def _fixed(runs, panel, friction, jobs):
    subset = {"contact-fit-v1": "fit", "contact-test-v1": "test"}[panel.name]
    path = runs / f"lag-{subset}-{SURFACES[friction]}-v1" / "complete.json"
    report = json.loads(path.read_text())
    require(report["settings"] == SETTINGS_SHA and report["friction"] == friction
            and report["code"] == sha(HERE / "timing_replay.py")
            and report["source"] == sha(runs / "contact-scenes-v1/complete.json")
            and report["panel_name"] == panel.name and report["panel"] == sha(panel / "complete.json")
            and tuple(report["delays"]) == DELAYS and tuple(report["corrections"]) == CORRECTIONS
            and report["eligible"] == len(jobs)
            and [r["file"] for r in report["rows"]] == [src.name for src, _ in jobs],
            "The fixed-offset replay and requested panel differ.")
    require(all(sha(HERE / key) == digest for key, digest in report["programs"].items()),
            "A fixed replay dependency changed.")
    return path, report


def worker(job):
    from praxis_sim.config import SimConfig, from_dict
    from praxis_sim.env import SimEnv
    settings, source, panel, dest, friction, fixed = job
    config = from_dict(SimConfig, settings)
    config.task.name = fixed["task"]
    config.scene.assets_dir = os.environ["PRAXIS_SIM_CACHE"]
    spec = config.env_config()
    spec.render = False
    with SimEnv(spec) as env:
        data, row = evaluate(env, source, panel, friction, fixed)
    target = dest / source.name
    partial = target.with_suffix(".partial")
    with partial.open("xb") as f:
        np.savez_compressed(f, **data)
    partial.replace(target)
    row["sha"] = sha(target)
    print(row["scene"], row["task"], row["first"], row["remaining"], row["matching_continuations"], flush=True)
    return row


def run(runs, panel, dest, workers=8, friction=1.):
    import mujoco
    runs, panel, dest = map(Path, (runs, panel, dest))
    if panel.parent == Path("."):
        panel = runs / panel
    require(not os.environ.get("SLURM_JOB_GPUS"), "Use a CPU allocation.")
    require(0 < workers <= int(os.environ.get("SLURM_CPUS_PER_TASK", workers)), "Invalid worker count.")
    require(friction in SURFACES, "Select an archived surface.")
    require(not dest.exists(), f"The destination already exists at {dest}.")
    settings = runs / "option-b-capture-v2/settings.json"
    require(sha(settings) == SETTINGS_SHA, "The simulator settings changed.")
    config = json.loads(settings.read_text())["config"]
    jobs = replay._jobs(runs, panel)
    lag_path, fixed = _fixed(runs, panel, friction, jobs)
    work = [(config, src, p, dest, friction, row)
            for (src, p), row in zip(jobs, fixed["rows"], strict=True)]
    dest.mkdir(parents=True, exist_ok=False)
    if workers == 1:
        rows = [worker(item) for item in work]
    else:
        with ProcessPoolExecutor(max_workers=min(len(jobs), workers)) as pool:
            rows = list(pool.map(worker, work))
    require(len({r["scene"] for r in rows}) == len(work)
            and all(sha(dest / r["file"]) == r["sha"] for r in rows), "A result is missing or changed.")
    programs = {key: sha(HERE / key) for key in (*fixed["programs"], "timing_replay.py", "timing_live.py")}
    report = dict(format=FORMAT, code=sha(Path(__file__)), programs=programs, settings=SETTINGS_SHA,
                  versions=dict(python=sys.version.split()[0], numpy=np.__version__, torch=str(torch.__version__),
                                mujoco=mujoco.__version__), job=os.environ.get("SLURM_JOB_ID"),
                  source=fixed["source"], panel=fixed["panel"], panel_name=panel.name,
                  lag=sha(lag_path), lag_name=lag_path.parent.name, friction=friction,
                  delays=DELAYS, offsets=CORRECTIONS, fit_delays=[0, 2, 4], unseen_delays=[1, 3],
                  decision_inputs=INPUTS, window=WINDOW, feedback_tick=H, retention_ticks=15,
                  eligible=len(rows), steps=sum(r["steps"] for r in rows), contacts=sum(r["contacts"] for r in rows),
                  matching_continuations=sum(r["matching_continuations"] for r in rows),
                  exact_diagonal=sum(r["exact_diagonal"] for r in rows),
                  missing36=[r["scene"] for r in rows if r["valid_ticks"] < WINDOW], rows=rows,
                  notes=["The first two axes give arm delay and initial finger offset in ticks.",
                         "All later finger commands use the single estimate measured after twelve steps.",
                         "Hand and object positions use metres. The fourth hand component records grip.",
                         "Displacements start at the trigger. The valid mask identifies measured ticks.",
                         "Touch codes use bit 1 for the left pad and bit 2 for the right pad.",
                         "Hits count steps from the trigger to first success. A miss has value -1.",
                         "Retention is measured fifteen ticks after success. Missing follow-up has value -1.",
                         "The remaining tape length and valid mask belong to the outcomes."])
    live.write_json(dest / "complete.json", report)
    print("Complete", len(rows), report["steps"], report["matching_continuations"], flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("runs", "panel", "dest"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--friction", type=float, choices=tuple(SURFACES), default=1.)
    run(**vars(parser.parse_args()))
