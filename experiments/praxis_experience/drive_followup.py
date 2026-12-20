"""Replay the frozen drive trials and follow each branch for fifteen more ticks.

The original deadline fixes official success. After that deadline the controller
holds its last wrist request and its last selected finger request. The existing
delay queue and response filter drive the simulator through the extension.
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

import drive_outcomes as score
import drive_trials as drive
from drive_trials import CANDIDATES, DELAYS, HERE, REGIMES, SWITCH, replay, require, sha

FORMAT = "drive-followup-v1"
EXTRA = 15
GRID = (12, 13)
FIELDS = ("success", "success_tick", "late", "confirmed", "continuous", "available",
          "extension_first_hit", "extension_first_hit_tick", "extension_steps", "done_at_deadline")
PROGRAMS = ("drive_trials.py", "drive_outcomes.py", "paired_layouts.py", *score.PROGRAMS)


def _delivery(u, plan, delay, regime):
    """Extend the original plan only after the controller has selected its final request."""
    tail = np.repeat(plan[-1:], EXTRA, axis=0)
    issued = drive._delivery(np.vstack((u, tail)), np.vstack((plan, tail)), delay, regime)
    original, extra = issued[:-EXTRA], issued[-EXTRA:]
    queued = np.vstack((u[len(u) - delay:, :12], np.repeat(u[-1:, :12], EXTRA - delay, axis=0)))
    np.testing.assert_array_equal(extra[:, :12], queued)
    np.testing.assert_array_equal(extra[:, 12], drive.drive_response.filter_commands(
        original[-1, 12], tail[:, 12], REGIMES[regime]))
    return original, extra


def _base(env, meta, u, q, v, panel, first):
    """Restore the original drive collector's branch state and full precision reference."""
    obs = env.reset(meta["scene"])
    require((env.prompt, env.task.name) == (meta["prompt"], meta["task"]), "The task or prompt changed.")
    names = replay.names_for(env)
    bodies = [env.model.body(name).id for name in names]
    geometry = {env.model.geom(name).id: i for i, name in enumerate(names)}
    pads = {int(g): 1 if "left" in name else 2 for g, name in env.task._pad_ids.items()}
    np.testing.assert_array_equal(env.model.geom_size[list(geometry)], panel["size"])
    record, ref = replay._reference(env, meta, u, q, v, panel, SWITCH, obs, pads, geometry, bodies)
    anchor = SWITCH if first is None else first
    target = int(np.linalg.norm(ref[1][anchor] - ref[0][anchor, 4:7], axis=1).argmin())
    tracker = drive._tracker(env, bodies[target], list(geometry)[target])
    conditions = np.zeros(len(u) + 1, dtype=bool)
    if ref[3][SWITCH]:
        obs = env.reset(meta["scene"])
        for tick in range(SWITCH + 1):
            replay._match_state(env, obs, tick, q, v)
            conditions[tick] = env.task.condition(env.data, obs.grip)
            if tick < SWITCH:
                obs = env.step(u[tick, :12], float(u[tick, 12]))
    return SimpleNamespace(record=record, ref=ref, bodies=bodies, pads=pads, geometry=geometry,
                           u=u, q=q, v=v, summary=meta["summary"], first=first, target=target,
                           tracker=tracker, conditions=conditions)


def _follow(env, prefix, branch, extra):
    """Keep the live clock and latch. A time-limit refusal leaves a masked suffix."""
    history = np.concatenate((prefix, branch["conditions"]))
    end = len(history) - 1
    hit = int(branch["success_tick"])
    require(env.task.status.success_tick == (hit if hit >= 0 else None), "The deadline latch changed.")
    done = np.zeros(EXTRA + 1, bool)
    ticks = np.full(EXTRA + 1, -1, np.int32)
    valid, condition, success = np.zeros((3, EXTRA), bool)
    done[0] = env.done()
    ticks[0] = getattr(env.task.status, "ticks", end)
    require(ticks[0] == end and extra.shape == (EXTRA, 13), "Inconsistent task clock or extension length.")
    blocked = None
    new_hit = -1
    bad = env.arm.bad_rows
    for i, command in enumerate(extra):
        t = end + i + 1
        try:
            obs = env.step(command[:12], float(command[12]))
        except (RuntimeError, ValueError, AssertionError, StopIteration) as exc:
            if not done[i]:
                raise
            blocked = dict(tick=t, reason=f"{type(exc).__name__} {exc}")
            break
        task_tick = getattr(obs.status, "ticks", obs.tick)
        if done[i] and (obs.tick != t or task_tick != t):
            blocked = dict(tick=t, reason=f"Clock stopped at environment {obs.tick} and task {task_tick}.")
            break
        require(obs.tick == task_tick == t and env.arm.bad_rows == bad, "The extension lost a command.")
        done[i + 1], ticks[i + 1] = env.done(), task_tick
        valid[i], condition[i], success[i] = True, env.task.condition(env.data, obs.grip), obs.status.success
        if hit < 0 and new_hit < 0 and success[i]:
            new_hit = t
        expected = hit if hit >= 0 else new_hit
        require(obs.status.success_tick == (expected if expected >= 0 else None)
                and success[i] == (expected >= 0), "The first success latch changed.")
    timeline = np.concatenate((history, condition[valid]))
    follow = np.zeros(EXTRA + 1, bool)
    follow_valid = np.zeros_like(follow)
    if hit >= 0:
        window = timeline[hit:hit + EXTRA + 1]
        follow[:len(window)] = window
        follow_valid[:len(window)] = True
    available = bool(follow_valid[-1])
    confirmed, continuous = available and bool(follow[-1]), available and bool(follow.all())
    if branch["retained"] >= 0:
        require(available and branch["retained"] == confirmed and branch["continuous_retention"] == continuous,
                "An originally observable follow-up changed.")
    return dict(success=hit >= 0, success_tick=hit, late=bool(branch["late_success"]),
                confirmed=confirmed, continuous=continuous, available=available,
                extension_first_hit=new_hit >= 0, extension_first_hit_tick=new_hit,
                extension_steps=int(valid.sum()), done_at_deadline=bool(done[0]),
                done=done, task_ticks=ticks, extension_valid=valid, extension_condition=condition,
                extension_success=success, followup_condition=follow, followup_valid=follow_valid,
                delivered_grip_extension=extra[:, 12].copy()), blocked


def _read(path, row, report, src, panel_hash, source, requested):
    require(row["file"] == src.name == path.name and row["sha"] == sha(path)
            and row["source"] == str(source[-1]["source"]) and row["panel"] == panel_hash,
            f"Drive trial artifact or source changed for {src.name}.")
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    score._verify(data, row, report, source, requested)
    return data


def evaluate(env, src, panel, archives):
    """Replay all 156 cells. Compare each original branch before taking any additional step."""
    meta, u, q, v, z = replay._inputs(src, panel)
    first = replay.trigger(z)
    plans = drive._candidates(u)
    base = _base(env, meta, u, q, v, z, first)
    source = meta, u, first, z
    panel_hash = sha(panel)
    cells = [None] * int(np.prod(GRID))
    blocked, digests = [], []
    arms = np.empty((GRID[0], EXTRA, 12))
    for path, row, report in archives:
        data = _read(path, row, report, src, panel_hash, source, plans[:, :, 12])
        require(base.target == row["target"], "The approach target changed.")
        digests.append(row["sha"])
        delay = report["delay"]
        for i, regime in enumerate(report["regimes"]):
            c = 4 * DELAYS.index(delay) + regime
            for k, plan in enumerate(plans):
                slot = c * GRID[1] + k
                require(cells[slot] is None, "Repeated follow-up cell.")
                issued, extra = _delivery(u, plan, delay, regime)
                branch = drive._branch(env, base, issued, c == k == 0)
                for key, measured in branch.items():
                    require(np.array_equal(data[key][i, k], measured),
                            f"Deadline mismatch for {src.name}, condition {c}, candidate {k}, field {key}.")
                if k == 0:
                    arms[c] = extra[:, :12]
                else:
                    np.testing.assert_array_equal(arms[c], extra[:, :12])
                cells[slot], refusal = _follow(env, base.conditions[:SWITCH+1], branch, extra)
                if refusal is not None:
                    blocked.append(dict(condition=c, candidate=k, **refusal))
    require(all(cell is not None for cell in cells), "Missing follow-up cells.")
    result = {}
    for key in cells[0]:
        values = np.stack([cell[key] for cell in cells])
        result[key] = values.reshape(*GRID, *values.shape[1:])
    row = dict(scene=meta["scene"], task=meta["task"], role=meta["role"], file=src.name,
               source=str(z["source"]), panel=panel_hash, trials=digests, deadline=len(u),
               max_ticks=int(env.max_ticks), branches=len(cells), nominal_verified=True, blocked=blocked,
               original_steps=(len(u) - SWITCH) * len(cells), missing=int((result["success"] & ~result["available"]).sum()))
    row.update({key: int(result[key].sum()) for key in FIELDS if "tick" not in key})
    result.update({key: row[key] for key in ("scene", "task", "role", "source", "panel", "trials",
                                               "deadline", "max_ticks")})
    result.update(conditions=CANDIDATES[:-1], candidates=CANDIDATES, last_request=plans[:, -1],
                  delivered_arm_extension=arms)
    return result, row


def worker(job):
    from praxis_sim.config import SimConfig, from_dict
    from praxis_sim.env import SimEnv
    config, src, panel, archives, dest = job
    cfg = from_dict(SimConfig, config)
    with np.load(panel, allow_pickle=False) as f:
        cfg.task.name = str(f["task"])
    cfg.scene.assets_dir = os.environ["PRAXIS_SIM_CACHE"]
    spec = cfg.env_config()
    spec.render = False
    with SimEnv(spec) as env:
        result, row = evaluate(env, src, panel, archives)
    path = dest / src.name
    partial = path.with_suffix(".partial")
    with partial.open("xb") as f:
        np.savez_compressed(f, **result)
    partial.replace(path)
    row["sha"] = sha(path)
    print(row["scene"], row["task"], row["branches"], row["extension_steps"], len(row["blocked"]), flush=True)
    return row


def run(runs, panel, dest, workers=12):
    import mujoco
    runs, panel, dest = map(Path, (runs, panel, dest))
    if panel.parent == Path("."):
        panel = runs / panel
    require(panel.name in replay.PANELS, "Use a frozen contact fit or development panel.")
    require(not os.environ.get("SLURM_JOB_GPUS") and 0 < workers <= int(os.environ.get("SLURM_CPUS_PER_TASK", workers)),
            "Use a CPU allocation with enough workers.")
    require(not dest.exists(), f"The destination already exists at {dest}.")
    settings = runs / "option-b-capture-v2/settings.json"
    require(sha(settings) == replay.SETTINGS_SHA, "Simulator settings changed.")
    config = json.loads(settings.read_text())["config"]
    jobs = replay._jobs(runs, panel)
    label = {"contact-fit-v1": "fit", "contact-test-v1": "test"}[panel.name]
    programs = {k: sha(HERE / k) for k in PROGRAMS}
    metadata, parents, archives = {}, {}, [[] for _ in jobs]
    for delay in DELAYS:
        folder = runs / f"drive-{label}-{delay}-v1"
        report, digest = score._manifest(folder, metadata, {k: programs[k] for k in score.PROGRAMS})
        rows = report.pop("rows")
        require(report["delay"] == delay and sorted(report["regimes"]) == list(range(len(REGIMES)))
                and report["panel_name"] == panel.name and len(rows) == len(jobs), "Unexpected trial grid.")
        parents[folder.name] = digest
        for batch, (src, _), row in zip(archives, jobs, rows, strict=True):
            batch.append((folder / src.name, row, report))
    versions = dict(python=sys.version.split()[0], numpy=np.__version__, mujoco=mujoco.__version__)
    require(versions == metadata["versions"], "Use the original simulator and numerical software versions.")
    work = [(config, src, panel_file, batch, dest) for (src, panel_file), batch in zip(jobs, archives, strict=True)]
    dest.mkdir(parents=True, exist_ok=False)
    if workers == 1:
        rows = list(map(worker, work))
    else:
        with ProcessPoolExecutor(max_workers=min(len(work), workers)) as pool:
            rows = list(pool.map(worker, work))
    require(len({row["scene"] for row in rows}) == len(jobs) and
            all(sha(dest / row["file"]) == row["sha"] for row in rows), "Incomplete follow-up artifacts.")
    totals = {k: sum(row[k] for row in rows) for k in ("branches", "original_steps", "missing", *FIELDS)
              if "tick" not in k}
    report = dict(format=FORMAT, code=sha(Path(__file__)), programs=programs, parents=parents, versions=versions,
                  job=os.environ.get("SLURM_JOB_ID"), source=metadata["source"], panel=metadata["panel"],
                  panel_name=panel.name, settings=metadata["settings"], switch=SWITCH, extra=EXTRA,
                  conditions=CANDIDATES[:-1], candidates=CANDIDATES, rates=REGIMES, layouts=len(rows),
                  nominal_verified=len(rows), blocked=sum(len(row["blocked"]) for row in rows), **totals, rows=rows,
                  notes=["The official success deadline remains the last recorded step.",
                         "All selected and transmitted commands and every recorded branch measurement match at that step.",
                         "The delay queue drains while the controller repeats its final requested wrist and finger values.",
                         "The finger response continues from its last delivered value.",
                         "Confirmation samples the task predicate fifteen ticks after the original first hit.",
                         "Continuous retention requires the predicate on every tick from the hit through the check.",
                         "Late marks hits whose confirmation requires the extension. Available marks completed checks.",
                         "An extension first hit counts only a new latch after a failed official attempt.",
                         "A missing hit uses tick -1. Extension validity masks any simulator refusal to step."])
    pending = dest / "complete.partial"
    pending.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    pending.replace(dest / "complete.json")
    print("Complete", len(rows), totals["branches"], totals["extension_steps"], report["blocked"], flush=True)
    return report


def load_followup(dest):
    """Verify a collected follow-up and return summaries in the original panel order."""
    dest = Path(dest)
    manifest = dest / "complete.json"
    info = json.loads(manifest.read_text())
    rows = info["rows"]
    require(info["format"] == FORMAT and info["extra"] == EXTRA and info["switch"] == SWITCH
            and info["layouts"] == len(rows) == len({r["scene"] for r in rows}) > 0,
            "Invalid follow-up manifest.")
    np.testing.assert_array_equal(info["conditions"], CANDIDATES[:-1])
    np.testing.assert_array_equal(info["candidates"], CANDIDATES)
    result = {k: [] for k in FIELDS}
    for row in rows:
        path = dest / row["file"]
        require(path.parent == dest and sha(path) == row["sha"], "The follow-up artifact changed.")
        with np.load(path, allow_pickle=False) as data:
            for k in ("scene", "task", "role", "deadline", "source", "panel", "trials"):
                np.testing.assert_array_equal(data[k], row[k])
            for k in FIELDS:
                values = data[k]
                require(values.shape == GRID, f"Invalid shape for {k}.")
                if "tick" not in k:
                    require(values.sum() == row[k], f"Inconsistent count for {k}.")
                result[k].append(values)
            np.testing.assert_array_equal(data["conditions"], CANDIDATES[:-1])
            np.testing.assert_array_equal(data["candidates"], CANDIDATES)
    result = {k: np.stack(v) for k, v in result.items()}
    result.update({k: np.asarray([row[k] for row in rows]) for k in ("scene", "task", "role", "deadline")})
    cutoff = result["deadline"][:, None, None]
    hit, new = result["success_tick"], result["extension_first_hit_tick"]
    require(np.all((hit >= -1) & (hit <= cutoff)) and np.array_equal(result["success"], hit >= 0)
            and np.array_equal(result["late"], (hit >= 0) & (hit + EXTRA > cutoff))
            and np.array_equal(result["available"], (hit >= 0) & (hit + EXTRA <= cutoff + result["extension_steps"]))
            and np.all(result["continuous"] <= result["confirmed"]) and np.all(result["confirmed"] <= result["available"])
            and np.array_equal(result["extension_first_hit"], new > cutoff)
            and np.all((new == -1) | ((hit == -1) & (new > cutoff) & (new <= cutoff + result["extension_steps"]))),
            "Invalid deadline or extension outcomes.")
    result["hashes"] = dict(manifest=sha(manifest), **{k: info[k] for k in
                            ("parents", "source", "panel", "programs", "settings", "code", "versions")})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("runs", "panel", "dest"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--workers", type=int, default=12)
    run(**vars(parser.parse_args()))
