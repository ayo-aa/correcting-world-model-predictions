"""Test small horizontal wrist edits just before a held object leaves the fingers.

The controller sees the current object tracks, pad contacts, measured hand,
recent commands and one complete twelve-command proposal. The evaluator
replays the recorded continuation and checks the original task deadline.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

import critic_goals
import drive_followup as follow
from drive_trials import HERE, SWITCH, replay, require, sha, _outcome
from response_design import HISTORY, HORIZON as H, MAX_OBJECTS as K

FORMAT = "placement-center-v1"
LIMIT, SLEW, MIN_EDIT = .024, .008, .001
AXES = tuple((d * x, d * y) for d in (.012, .024) for x, y in ((1, 0), (-1, 0), (0, 1), (0, -1)))
LABELS = ("original", "center", "current", "half", "strong", "outside", "reverse", "left", "right",
          "x12", "minus_x12", "y12", "minus_y12", "x24", "minus_x24", "y24", "minus_y24")
MEASURES = (*follow.FIELDS, "changed_ticks", "edited_windows", "ik_misses", "failed")
PROGRAMS = ("critic_goals.py", "placement_goal.py", "drive_followup.py", *follow.PROGRAMS)


@dataclass(frozen=True)
class Release:
    index: int
    offset: int
    goal: np.ndarray
    center: np.ndarray
    predicted: np.ndarray
    current_delta: np.ndarray
    delta: np.ndarray


def _aim(xy, center, goal):
    """Move inward to a placement center or outward past an exclusion radius."""
    v = center - xy
    distance = np.linalg.norm(v)
    if goal[6] > 0:
        return v
    if distance < 1.e-9:
        return np.zeros(2)
    return -v * (max(0., goal[4] + .005 - distance) / distance)


def _project(hand, xyz, request):
    """Carry the observed wrist-to-object vector through the planned rigid motion."""
    from praxis_sim.robot import pose7_to_pos_rot, pose12_to_pos_rot
    p, r = pose7_to_pos_rot(np.r_[hand[:3], hand[7:11]])
    target, rotation = pose12_to_pos_rot(request[:12])
    return (target + rotation @ (r.T @ (xyz - p)))[:2]


def locate(past, proposal, hand, positions, touch, size, goals):
    """Select a prompt-relevant grasp whose proposed gap reaches the observed width."""
    n = len(size)
    require(past.shape == (HISTORY, 13) and proposal.shape == (H, 13) and hand.shape == (3, 11)
            and positions.shape == (3, n, 3) and touch.shape == (3, n) and goals.shape == (K, 8),
            "Invalid local placement inputs.")
    threshold = float(hand[-1, 3]) + .02
    opening = np.flatnonzero(proposal[:, 12] <= threshold)
    if not len(opening) or past[-1, 12] <= threshold or proposal[:, 12].min() > past[-1, 12] - .04:
        return None
    relative = positions - hand[:, None, 4:7]
    distance = np.linalg.norm(relative[-1], axis=-1)
    steady = np.linalg.norm(relative - relative[-1:], axis=-1).max(0) <= .008
    bilateral = touch[-1] == 3
    recent = (touch[:-1] == 3).any(0) & (touch[-1] > 0) & steady
    active = (goals[:n, 0] == 1) & (goals[:n, 7] == 1) & (goals[:n, 6] != 0)
    close = distance <= np.linalg.norm(size, axis=1) + .012
    candidates = np.flatnonzero(active & close & (bilateral | recent))
    if not len(candidates):
        return None
    i = int(min(candidates, key=lambda k: (not bilateral[k], distance[k], k)))
    offset = int(opening[0])
    goal, xyz = goals[i].copy(), positions[-1, i]
    center = xyz[:2] + goal[1:3]
    predicted = _project(hand[-1], xyz, proposal[offset])
    return Release(i, offset, goal, center, predicted, _aim(xyz[:2], center, goal), _aim(predicted, center, goal))


def changes(event):
    """Use fixed direction controls and gains for every object and goal."""
    x, y = event.delta
    outside = event.goal[6] < 0 or np.linalg.norm(event.delta) > event.goal[4]
    return np.asarray([(0., 0.), (x, y), event.current_delta, (.5*x, .5*y), (1.5*x, 1.5*y),
                       event.delta * outside, (-x, -y), (-y, x), (y, -x), *AXES], dtype=float)


def edit(proposal, event, action, returning=False):
    """Bound the offset and its per-tick change at both ends of the proposal."""
    requested = changes(event)[action]
    length = np.linalg.norm(requested)
    result = proposal.copy()
    if length < MIN_EDIT:
        return result
    j = np.arange(H)
    # Keep a three-tick plateau around release. Shorten either ramp at a command boundary.
    peak = min(length, LIMIT)
    plateau = np.maximum(0., peak - SLEW * np.maximum(0, np.abs(j - event.offset) - 1))
    # Complete a prior return before starting another edit on the next proposal.
    distance = np.minimum(plateau, SLEW * np.minimum(j + (0 if returning else 1), H - j))
    result[:, :2] += distance[:, None] * (requested / length)
    return result


def _goals(env, xyz, size):
    n = len(size)
    return critic_goals.encode(env, np.pad(xyz, ((0, K-n), (0, 0))),
                               np.pad(size, ((0, K-n), (0, 0))), np.arange(K) < n)


def _reference(env, src, panel):
    meta, u, q, v, z = replay._inputs(src, panel)
    obs = env.reset(meta["scene"])
    require(env.prompt == meta["prompt"] and env.task.name == meta["task"], "Unexpected task or prompt.")
    require(np.array_equal(env.cfg.frame.base_offset, np.zeros(3)), "Use the original world frame.")
    names = replay.names_for(env)
    bodies = [env.model.body(name).id for name in names]
    geometry = {env.model.geom(name).id: i for i, name in enumerate(names)}
    pads = {int(g): 1 if "left" in name else 2 for g, name in env.task._pad_ids.items()}
    size = env.model.geom_size[list(geometry)].copy()
    np.testing.assert_array_equal(size, z["size"])
    record, ref = replay._reference(env, meta, u, q, v, z, SWITCH, obs, pads, geometry, bodies)
    require(np.array_equal(z["tick"], np.arange(SWITCH, len(u)-H+1, H)), "The planned decision clock changed.")
    return SimpleNamespace(meta=meta, u=u, q=q, v=v, ticks=z["tick"].astype(int), names=names,
                           bodies=bodies, geometry=geometry, pads=pads, size=size, ref=ref, record=record)


def _rollout(env, base, action, only=None):
    """Recompute later releases from this branch's own hand, contacts and object tracks."""
    u = base.u
    obs = env.reset(base.meta["scene"])
    issued = u.copy()
    hand, xyz, touch = (np.empty_like(a) for a in base.ref[:3])
    predicate = np.empty(len(u) + 1, bool)
    n = len(base.ticks)
    trace = dict(held=np.full(n, -1, np.int16), opening=np.full(n, -1, np.int16),
                 changed=np.zeros(n, np.int16), goal=np.zeros((n, 8)), object_xyz=np.zeros((n, 3)),
                 predicted_xy=np.zeros((n, 2)), target_xy=np.zeros((n, 2)), shift=np.zeros((n, H, 2)),
                 object_after=np.zeros((n, 3)), free_tick=np.full(n, -1, np.int32))
    clock = {t: j for j, t in enumerate(base.ticks) if only is None or t == only}
    identical = True
    for t in range(len(u) + 1):
        require(obs.tick == t, "The placement replay lost a step.")
        if identical:
            replay._match_state(env, obs, t, base.q, base.v)
        hand[t], xyz[t] = replay.sensors(env, obs, base.bodies)
        touch[t] = replay.contacts(env, base.pads, base.geometry)[0]
        predicate[t] = env.task.condition(env.data, obs.grip)
        if t == len(u):
            break
        if t in clock:
            j = clock[t]
            request = u[t:t+H]
            local = slice(t-2, t+1)
            event = locate(issued[t-HISTORY:t], request, hand[local], xyz[local], touch[local],
                           base.size, _goals(env, xyz[t], base.size))
            if event is not None:
                returning = not np.array_equal(issued[t-1, :2], u[t-1, :2])
                candidate = edit(request, event, action, returning=returning)
                delta = candidate[:, :2].astype(float) - request[:, :2]
                require(np.array_equal(candidate[:, 2:], request[:, 2:]) and np.isfinite(delta).all()
                        and np.linalg.norm(delta, axis=1).max() <= LIMIT + 1.e-6
                        and np.linalg.norm(np.diff(np.pad(delta, ((1, 1), (0, 0))), axis=0), axis=1).max()
                        <= SLEW + 1.e-6, "The edit exceeded its physical bounds.")
                issued[t:t+H] = candidate
                trace["held"][j], trace["opening"][j] = event.index, event.offset
                trace["goal"][j], trace["object_xyz"][j] = event.goal, xyz[t, event.index]
                trace["predicted_xy"][j], trace["target_xy"][j] = event.predicted, event.center
                trace["shift"][j], trace["changed"][j] = delta, np.any(delta != 0., axis=1).sum()
        identical = identical and np.array_equal(issued[t], u[t])
        obs = env.step(issued[t, :12], float(issued[t, 12]))
    offsets = issued[:, :2].astype(float) - u[:, :2]
    require(np.linalg.norm(np.diff(offsets, axis=0), axis=1).max() <= SLEW + 1.e-6,
            "The horizontal adjustment changed too quickly across proposals.")
    require(env.arm.bad_rows == 0, "A placement command failed.")
    if only is not None:
        require(trace["held"][clock[only]] >= 0, "The selected original opening changed before intervention.")
    if identical:
        require(env.summary() == base.meta["summary"], "The unedited task outcome changed.")
        for measured, ref in zip((hand, xyz, touch), base.ref[:3], strict=True):
            np.testing.assert_array_equal(measured, ref)
    for j in np.flatnonzero(trace["held"] >= 0):
        t, i = base.ticks[j], trace["held"][j]
        trace["object_after"][j] = xyz[t+H, i]
        free = np.flatnonzero(touch[t+1:t+H+1, i] == 0)
        if len(free):
            trace["free_tick"][j] = t + 1 + free[0]
    branch = _outcome(obs.status.success_tick, predicate)
    branch["conditions"] = predicate[1:]
    misses, failed = env.arm.ik_misses, bool(obs.status.failed)
    held = np.repeat(issued[-1:], follow.EXTRA, axis=0)
    measured, blocked = follow._follow(env, predicate[:1], branch, held)
    measured.update(changed_ticks=int(trace["changed"].sum()), edited_windows=int((trace["changed"] > 0).sum()),
                    ik_misses=misses, failed=failed)
    return measured, trace, blocked


def evaluate(env, src, panel):
    """Compare the same action at every eligible opening and at each isolated native opening."""
    base = _reference(env, src, panel)
    native = _rollout(env, base, 0)
    eligible = np.flatnonzero(native[1]["held"] >= 0)
    ticks = base.ticks[eligible]
    all_runs = [native]
    single = [[] for _ in eligible]
    simulated = 1
    for action in range(1, len(LABELS)):
        run = _rollout(env, base, action) if len(ticks) else native
        simulated += int(bool(len(ticks)))
        all_runs.append(run)
    for i, (j, tick) in enumerate(zip(eligible, ticks, strict=True)):
        for action, run in enumerate(all_runs):
            if not action:
                single[i].append(native)
            elif run[0]["edited_windows"] == 1 and run[1]["changed"][j]:
                # Every other command matches the original proposal.
                single[i].append(run)
            elif not np.any(edit(base.u[tick:tick+H], _event(native[1], j), action) != base.u[tick:tick+H]):
                single[i].append(native)
            else:
                single[i].append(_rollout(env, base, action, int(tick)))
                simulated += 1
    blocked = [dict(action=LABELS[k], only=None, **a[2]) for k, a in enumerate(all_runs) if a[2]]
    blocked += [dict(action=LABELS[k], only=int(ticks[i]), **a[2]) for i, runs in enumerate(single)
                for k, a in enumerate(runs) if a[2]]
    result = {key: np.stack([run[0][key] for run in all_runs]) for key in all_runs[0][0]}
    result.update({key: np.stack([run[1][key] for run in all_runs]) for key in native[1]})
    result["single_ticks"] = ticks
    for key in MEASURES:
        result["single_" + key] = np.asarray([[a[0][key] for a in runs] for runs in single],
                                             dtype=result[key].dtype).reshape(len(ticks), len(LABELS))
    for key in ("object_after", "free_tick", "shift"):
        result["single_" + key] = np.asarray([[a[1][key][j] if a[1]["held"][j] >= 0 else native[1][key][j]
                                              for a in runs] for j, runs in zip(eligible, single, strict=True)],
                                             dtype=result[key].dtype).reshape(len(ticks), len(LABELS), *result[key].shape[2:])
    row = dict(scene=base.meta["scene"], task=base.meta["task"], role=base.meta["role"], file=src.name,
               source=sha(src), panel=sha(panel), deadline=len(base.u), max_ticks=int(env.max_ticks),
               eligible=ticks.tolist(), targets=[base.names[native[1]["held"][j]] for j in eligible],
               simulated=simulated, blocked=blocked, nominal_verified=True)
    row.update({key: result[key].tolist() for key in MEASURES})
    row.update({"single_" + key: result["single_" + key].tolist() for key in MEASURES})
    result.update({key: row[key] for key in ("scene", "task", "role", "source", "panel", "deadline", "max_ticks")})
    result.update(labels=LABELS, objects=base.names, ticks=base.ticks, size=base.size)
    return result, row


def _event(trace, j):
    goal = trace["goal"][j]
    current = trace["object_xyz"][j, :2]
    center, predicted = trace["target_xy"][j], trace["predicted_xy"][j]
    return Release(int(trace["held"][j]), int(trace["opening"][j]), goal, center, predicted,
                   _aim(current, center, goal), _aim(predicted, center, goal))


def summarize(rows):
    """Count every native failure, including layouts with no releasable object."""
    native = np.asarray([r["success"][0] for r in rows], bool)
    eligible = np.array([bool(r["eligible"]) for r in rows])
    y = np.asarray([r["success"] for r in rows], bool)
    confirmed = np.asarray([r["confirmed"] for r in rows], bool)
    single = np.asarray([np.any(r["single_success"]) for r in rows]) | native
    single_held = np.asarray([np.any(r["single_confirmed"]) for r in rows]) | confirmed[:, 0]
    def count(mask):
        return int(np.sum(mask))
    def rescued(mask):
        return [r["scene"] for r, ok, success in zip(rows, mask, native, strict=True) if ok and not success]
    def reference(hits, held):
        return dict(successes=count(hits), rescues=count(hits & ~native), rescue_scenes=rescued(hits),
                    confirmed=count(held), confirmed_rescues=count(held & ~native))
    methods = {}
    for k, label in enumerate(LABELS):
        hits = y[:, k]
        harms = native & ~hits
        stats = {key: sum(int(r[key][k]) for r in rows) for key in
                 ("changed_ticks", "edited_windows", "late", "continuous", "extension_first_hit", "ik_misses", "failed")}
        methods[label] = dict(**reference(hits, confirmed[:, k]), harms=count(harms),
                              net=count(hits) - count(native), changed_layouts=sum(r["changed_ticks"][k] > 0 for r in rows),
                              harm_scenes=[r["scene"] for r, lost in zip(rows, harms, strict=True) if lost], **stats)
    any_action = y.any(1)
    return dict(layouts=len(rows), native_successes=count(native), failures=count(~native),
                eligible_layouts=count(eligible), eligible_openings=sum(len(r["eligible"]) for r in rows),
                eligible_failures=count(eligible & ~native), ineligible_failures=count(~eligible & ~native),
                unreachable_scenes=rescued(~eligible), eligibility_ceiling=count(eligible | native),
                methods=methods, repeated_oracle=reference(any_action, confirmed.any(1)),
                single_oracle=reference(single, single_held),
                combined_oracle=reference(any_action | single, confirmed.any(1) | single_held))


def worker(job):
    from praxis_sim.config import SimConfig, from_dict
    from praxis_sim.env import SimEnv
    config, src, panel, dest = job
    cfg = from_dict(SimConfig, config)
    with np.load(panel, allow_pickle=False) as f:
        cfg.task.name = str(f["task"])
    cfg.scene.assets_dir = os.environ["PRAXIS_SIM_CACHE"]
    spec = cfg.env_config()
    spec.render = False
    with SimEnv(spec) as env:
        result, row = evaluate(env, src, panel)
    target = dest / src.name
    tmp = target.with_suffix(".partial")
    with tmp.open("xb") as f:
        np.savez_compressed(f, **result)
    tmp.replace(target)
    row["sha"] = sha(target)
    print(row["scene"], row["task"], len(row["eligible"]), row["simulated"], flush=True)
    return row


def run(runs, panel, dest, workers=12):
    import mujoco
    runs, panel, dest = map(Path, (runs, panel, dest))
    if panel.parent == Path("."):
        panel = runs / panel
    require(panel.name in replay.PANELS, "Use the frozen fit or development panel.")
    require(not os.environ.get("SLURM_JOB_GPUS") and 0 < workers <= int(os.environ.get("SLURM_CPUS_PER_TASK", workers)),
            "Use a CPU allocation with enough workers.")
    require(not dest.exists(), f"The destination already exists at {dest}.")
    settings = runs / "option-b-capture-v2/settings.json"
    require(sha(settings) == replay.SETTINGS_SHA, "Simulator settings changed.")
    config = json.loads(settings.read_text())["config"]
    jobs = replay._jobs(runs, panel)
    work = [(config, src, file, dest) for src, file in jobs]
    dest.mkdir(parents=True, exist_ok=False)
    if workers == 1:
        rows = list(map(worker, work))
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(work))) as pool:
            rows = list(pool.map(worker, work))
    require(len({row["scene"] for row in rows}) == len(jobs) and
            all(sha(dest / row["file"]) == row["sha"] for row in rows), "Incomplete placement artifacts.")
    report = dict(format=FORMAT, code=sha(Path(__file__)), programs={k: sha(HERE / k) for k in PROGRAMS},
                  versions=dict(python=sys.version.split()[0], numpy=np.__version__, mujoco=mujoco.__version__),
                  job=os.environ.get("SLURM_JOB_ID"), source=sha(runs / "contact-scenes-v1/complete.json"),
                  panel=sha(panel / "complete.json"), panel_name=panel.name, settings=sha(settings),
                  switch=SWITCH, horizon=H, extra=follow.EXTRA, labels=LABELS, limit_m=LIMIT, slew_m=SLEW,
                  min_edit_m=MIN_EDIT, axes=AXES, layouts=len(rows), simulated=sum(r["simulated"] for r in rows),
                  nominal_verified=len(rows), blocked=sum(len(r["blocked"]) for r in rows),
                  summary=summarize(rows), by_task={name: summarize([r for r in rows if r["task"] == name])
                                                 for name in sorted({r["task"] for r in rows})}, rows=rows,
                  notes=["The first 21 commands and all partial final proposals remain unedited.",
                         "The selector uses current tracks, goal geometry, pad contacts and one twelve-command proposal.",
                         "A bilateral grasp or recent bilateral contact with steady relative position identifies a held object.",
                         "The release request crosses the measured closure plus 0.02 and drops by at least 0.04.",
                         "The center action projects rigid wrist transport to the proposed opening.",
                         "The current action aims from the measured object position. Outside gates centering by tolerance.",
                         "Each repeated policy rechecks eligibility on its own measured trajectory.",
                         "The single-opening diagnostic changes only one eligible native window.",
                         "Hindsight maxima and the eligibility ceiling describe the tested interventions.",
                         "Each result uses the original deadline. The last selected request repeats for fifteen extra ticks.",
                         "Confirmation checks the predicate fifteen ticks after an official hit.",
                         "Extension first hits remain separate. Late marks hits requiring the extra ticks."])
    tmp = dest / "complete.partial"
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(dest / "complete.json")
    print(json.dumps(report["summary"]), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("runs", "panel", "dest"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--workers", type=int, default=12)
    run(**vars(parser.parse_args()))
