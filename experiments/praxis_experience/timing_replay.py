"""Replay recorded arm and finger commands with independent delays at the first grip trigger.

Each matrix uses hidden arm delay for rows and chosen finger delay for columns.
Success means the simulator first reports success by the indicated horizon.
The original recording fixes the terminal horizon for every branch of a scene.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np

from collect_response import SETTINGS_SHA, contacts, names_for, reset_branch, sensors, sha, snapshot
from contact_panel import LABELS, LEVELS, source_history
from contact_scenes import filename, plan
from contact_tape import first_probe
from response_design import HISTORY, HORIZON as H


DELAYS = tuple(range(5))
CORRECTIONS = tuple(range(5))
WINDOWS = (H, 2 * H)
PANELS = {"contact-test-v1": ("test",), "contact-fit-v1": ("fit", "select")}
FIELDS = ("hits", "success", "success12", "hand_mm12", "object_mm12", "hand_mm24", "object_mm24")
HERE = Path(__file__).parent


def require(condition, message):
    if not condition:
        raise ValueError(message)


def delayed_tape(u, tick, arm, fingers):
    """Prime each queue from the preceding raw commands and preserve the prefix."""
    require(u.ndim == 2 and u.shape[1] == 13, "Expected a sequence of 13-component commands.")
    require(all(isinstance(t, (int, np.integer)) for t in (tick, arm, fingers))
            and arm in DELAYS and fingers in CORRECTIONS and max(arm, fingers) <= tick < len(u),
            "The delay requires a valid trigger and enough preceding raw commands.")
    delivered = u.copy()
    delivered[tick:, :12] = u[tick - arm:len(u) - arm, :12]
    delivered[tick:, 12] = u[tick - fingers:len(u) - fingers, 12]
    return delivered


def trigger(z):
    """Choose the first qualifying decision using the original proposal and its history."""
    for i, tick in enumerate(z["tick"]):
        if z["already"][i]:
            break
        if first_probe(tick, False, z["prior_hand"][i, -1], z["prior_obj"][i, -1],
                       z["requested"][i, 0]):
            return int(tick)
    return None


def displacement(hand, obj, original_hand, original_obj, window):
    """Average Euclidean distances over ticks and all tracked objects in millimetres."""
    if min(map(len, (hand, obj, original_hand, original_obj))) < window:
        return None, None
    pinch = hand[:window, 4:7] - original_hand[:window, 4:7]
    objects = obj[:window] - original_obj[:window]
    return tuple(float(1000. * np.linalg.norm(v, axis=-1).mean()) for v in (pinch, objects))


def _match_state(env, obs, t, q, v):
    require(obs.tick == t and np.array_equal(env.data.qpos, q[t])
            and np.array_equal(env.data.qvel, v[t]), f"Original simulator state differs at tick {t}.")


def _reference(env, meta, u, q, v, z, first, obs, pads, geometry, bodies):
    """Verify the original path and save full precision positions for the paired distances."""
    require(len(q) == len(v) == len(u) + 1 and np.isfinite(u).all(),
            "The command and simulator histories disagree.")
    hand, obj, touch, success = [], [], [], []
    record = None
    for t in range(len(u) + 1):
        _match_state(env, obs, t, q, v)
        h, p = sensors(env, obs, bodies)
        hand.append(h)
        obj.append(p)
        touch.append(contacts(env, pads, geometry)[0])
        success.append(bool(obs.status.success))
        if t == first:
            record = snapshot(env)
        if t < len(u):
            obs = env.step(u[t, :12], float(u[t, 12]))
    require(env.summary() == meta["summary"], "Original simulator summary differs.")
    hand, obj, touch, success = map(np.asarray, (hand, obj, touch, success))
    ticks = z["tick"]
    before = ticks[:, None] + np.arange(-HISTORY, 1)
    after = ticks[:, None] + np.arange(1, H + 1)
    checks = (
        (hand[before], z["prior_hand"]), (obj[before], z["prior_obj"]),
        (touch[ticks], z["touch0"]), (success[ticks], z["already"]),
        (hand[after], z["hand"][:, 0, 0]), (obj[after], z["obj"][:, 0, 0]),
        (touch[after], z["touch"][:, 0, 0]), (success[ticks + H], z["flags"][:, 0, 0, 0]),
    )
    for actual, expected in checks:
        np.testing.assert_array_equal(actual.astype(expected.dtype), expected)
    return record, (hand, obj, touch, success)


def _branch(env, record, issued, first, ref, q, v, pads, geometry, bodies, nominal):
    reset_branch(env, record)
    require(np.array_equal(env.data.qpos, q[first]) and np.array_equal(env.data.qvel, v[first]),
            "The restored branch differs from the trigger state.")
    hand, obj, checked = [], [], 0
    for t, cmd in enumerate(issued, first + 1):
        obs = env.step(cmd[:12], float(cmd[12]))
        require(obs.tick == t, f"The replay clock differs at tick {t}.")
        code, count = contacts(env, pads, geometry)
        checked += count
        if nominal or t <= first + max(WINDOWS):
            h, p = sensors(env, obs, bodies)
            hand.append(h)
            obj.append(p)
        if nominal:
            _match_state(env, obs, t, q, v)
            require(np.array_equal(h, ref[0][t]) and np.array_equal(p, ref[1][t])
                    and np.array_equal(code, ref[2][t]) and bool(obs.status.success) == ref[3][t],
                    f"The nominal observation differs at tick {t}.")
    require(env.arm.bad_rows == record[0][4], "The simulator rejected a delivered command.")
    hit = env.task.status.success_tick
    require(hit is None or first < hit <= first + len(issued), "Invalid first success tick.")
    delay = -1 if hit is None else int(hit - first)
    result = dict(hits=delay, success=delay > 0, success12=0 < delay <= H)
    hand, obj = np.asarray(hand), np.asarray(obj)
    for window in WINDOWS:
        distance = displacement(hand, obj, ref[0][first + 1:], ref[1][first + 1:], window)
        result[f"hand_mm{window}"], result[f"object_mm{window}"] = distance
    return result, checked


def _inputs(path, panel):
    meta, u, ticks, (q, v) = source_history(path)
    with np.load(panel, allow_pickle=False) as f:
        z = {k: f[k] for k in f.files}
    require(meta["world"] == 0 and meta["method"] == "native" and str(z["source"]) == sha(path)
            and meta["scene"] == int(z["scene"]) and meta["task"] == str(z["task"])
            and tuple(z["menu"]) == LABELS and tuple(z["settings"]) == LEVELS
            and z["tick"].tolist() == ticks == list(range(21, len(u) - H + 1, H)),
            f"Panel and original episode differ for {path.name}.")
    for expected, offset in ((z["past"], np.arange(-HISTORY, 0)),
                             (z["requested"][:, 0], np.arange(H))):
        actual = u[z["tick"][:, None] + offset]
        np.testing.assert_array_equal(actual.astype(expected.dtype), expected)
    return meta, u, q, v, z


def evaluate(env, path, panel, friction=1.):
    """Run every pair to the original end, including steps after the first success."""
    require(np.isfinite(friction) and friction > 0., "Supply a positive finite pad friction multiplier.")
    meta, u, q, v, z = _inputs(path, panel)
    first = trigger(z)
    obs = env.reset(meta["scene"])
    require((env.prompt, env.task.name) == (meta["prompt"], meta["task"]),
            "The simulator loaded a different task or prompt.")
    names = names_for(env)
    bodies = [env.model.body(k).id for k in names]
    geometry = {env.model.geom(k).id: i for i, k in enumerate(names)}
    pads = {int(g): (1 if "left" in name else 2) for g, name in env.task._pad_ids.items()}
    ids = sorted(pads)
    require(len(ids) == 4 and len(geometry) == len(names) > 0
            and min(env.model.geom_priority[ids]) > max(env.model.geom_priority[list(geometry)]),
            "The object and finger geometries do not establish pad friction priority.")
    base = env.model.geom_friction[ids, 0].copy()
    record, ref = _reference(env, meta, u, q, v, z, first, obs, pads, geometry, bodies)
    remaining = None if first is None else len(u) - first
    missing = [w for w in WINDOWS if remaining is None or remaining < w]
    row = dict(task=meta["task"], role=meta["role"], scene=meta["scene"], file=path.name,
               source=str(z["source"]), panel=sha(panel), first=first, remaining=remaining,
               original_steps=len(u), steps=0, contacts=0, eligible=first is not None,
               nominal_verified=None, missing_windows=missing)
    row.update({k: None for k in FIELDS})
    if first is None:
        return row
    cells = []
    try:
        env.model.geom_friction[ids, 0] = base * friction
        for d in DELAYS:
            current = []
            for c in CORRECTIONS:
                nominal = friction == 1. and d == c == 0
                issued = delayed_tape(u, first, d, c)[first:]
                result, checked = _branch(env, record, issued, first, ref, q, v, pads,
                                          geometry, bodies, nominal)
                if nominal:
                    require(env.summary() == meta["summary"], "The nominal branch summary differs.")
                    row["nominal_verified"] = True
                row["steps"] += len(issued)
                row["contacts"] += checked
                current.append(result)
            cells.append(current)
    finally:
        env.model.geom_friction[ids, 0] = base
    for key in FIELDS:
        if cells[0][0][key] is not None:
            row[key] = [[result[key] for result in level] for level in cells]
    return row


def _jobs(runs, panel):
    """Match every panel file to its original native episode and frozen protocol."""
    source = runs / "contact-scenes-v1"
    require(panel.name in PANELS and panel.parent.resolve() == runs.resolve(),
            "Use the original contact-test-v1 or contact-fit-v1 panel under RUNS.")
    src = json.loads((source / "complete.json").read_text())
    info = json.loads((panel / "complete.json").read_text())
    roles = PANELS[panel.name]
    require(tuple(info["roles"]) == roles and info["training"] == ("fit" in roles)
            and info["paths"] == sha(source / "complete.json")
            and src["settings"] == info["settings"] == SETTINGS_SHA,
            "Panel settings or source lineage differ.")
    for file, digest in {**src["code"], "contact_panel.py": info["program"],
                         "contact_branches.py": info["collector"]}.items():
        require(sha(HERE / file) == digest, f"The archived program differs for {file}.")
    expected = [(r, t, s) for r, t, s in plan() if r in roles]
    original = [z for z in src["rows"] if z["role"] in roles]
    lookup = {r["file"]: r for r in info["rows"]}
    require([(v["role"], v["task"], v["scene"]) for v in original] == expected
            and len(expected) == len(lookup) == len(info["rows"]),
            "The panel has missing, duplicate or unexpected layouts.")
    jobs = []
    for (role, task, scene), ref in zip(expected, original, strict=True):
        name = filename(role, task, scene)
        require(name == ref["file"] and name in lookup and sha(source / name) == ref["sha"]
                and sha(panel / name) == lookup[name]["sha"], f"Archive mismatch for {name}.")
        jobs.append((source / name, panel / name))
    return jobs


def worker(job):
    from praxis_sim.config import SimConfig, from_dict
    from praxis_sim.env import SimEnv
    settings, source, panel, friction = job
    config = from_dict(SimConfig, settings)
    with np.load(panel, allow_pickle=False) as z:
        config.task.name = str(z["task"])
    config.scene.assets_dir = os.environ["PRAXIS_SIM_CACHE"]
    spec = config.env_config()
    spec.render = False
    with SimEnv(spec) as env:
        row = evaluate(env, source, panel, friction)
    print(row["scene"], row["task"], row["first"], row["steps"], row["missing_windows"], flush=True)
    return row


def run(runs, panel, dest, workers=8, friction=1.):
    runs, panel, dest = map(Path, (runs, panel, dest))
    if panel.parent == Path("."):
        panel = runs / panel
    require(not os.environ.get("SLURM_JOB_GPUS"), "Run this experiment on a CPU allocation.")
    require(0 < workers <= int(os.environ.get("SLURM_CPUS_PER_TASK", workers)),
            "The worker count must fit the CPU allocation.")
    require(np.isfinite(friction) and friction > 0., "Supply a positive finite pad friction multiplier.")
    require(not dest.exists(), f"The destination already exists at {dest}.")
    settings = runs / "option-b-capture-v2" / "settings.json"
    require(sha(settings) == SETTINGS_SHA, "The simulator settings differ from the original run.")
    config = json.loads(settings.read_text())["config"]
    jobs = [(config, src, path, friction) for src, path in _jobs(runs, panel)]
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        rows = list(pool.map(worker, jobs))
    require(len({r["scene"] for r in rows}) == len(jobs), "Duplicate or missing simulator results.")
    programs = ("contact_panel.py", "contact_tape.py", "contact_scenes.py", "collect_response.py",
                "local_branches.py", "grip_replay.py", "praxis_factorial.py", "response_design.py")
    report = dict(
        panel=sha(panel / "complete.json"), source=sha(runs / "contact-scenes-v1" / "complete.json"),
        panel_name=panel.name, settings=SETTINGS_SHA, code=sha(Path(__file__)),
        programs={k: sha(HERE / k) for k in programs}, job=os.environ.get("SLURM_JOB_ID"),
        delays=DELAYS, corrections=CORRECTIONS, fit_delays=[0, 2, 4], unseen_delays=[1, 3],
        friction=friction, windows=WINDOWS, eligible=sum(r["eligible"] for r in rows),
        missing_windows={str(w): [r["scene"] for r in rows if w in r["missing_windows"]] for w in WINDOWS},
        steps=sum(r["steps"] for r in rows), contacts=sum(r["contacts"] for r in rows), rows=rows,
        notes=[
            "Rows index arm delay and columns index finger delay. Both use ticks.",
            "Hits give ticks from the trigger to first success. A miss has value -1.",
            "The success field uses the original recording length. The success12 field uses 12 steps.",
            "Hand distance uses the pinch point. Object distance weights all tracked bodies equally.",
            "Distances average Euclidean errors in millimetres across all steps in each complete window."])
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    dest.mkdir(parents=True, exist_ok=False)
    with (dest / "complete.json").open("x") as f:
        f.write(text)
    print("Complete", len(rows), report["eligible"], report["steps"], report["missing_windows"], flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("runs", "panel", "dest"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--friction", type=float, default=1.)
    run(**vars(parser.parse_args()))
