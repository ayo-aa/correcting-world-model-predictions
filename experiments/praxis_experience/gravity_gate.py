"""Measure recoverable losses under a posture-dependent gravity error on fitting and selection layouts."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys

import numpy as np

import joint_gate
from drive_followup import _base, PROGRAMS as DRIVE_PROGRAMS
from drive_trials import SWITCH, HERE, sha, replay
from joint_gravity import GROUPS, LEVELS, SIGNS, TOLERANCE_NM, gravity, machines
from joint_response import MAX_EDIT, ZERO, require
from paired_layouts import stratified
from response_design import GROUP

FORMAT = "gravity-gate-v1"
METHODS = ("native", "disturbed", "gravity_oracle", "fixed_pose")
KEYS = joint_gate.KEYS + ("joint_mae_mrad", "joint_rms_mrad", "early_joint_mae_mrad",
                           "edit_change_mrad", "edit_at_bound", "late", "extension_hit_tick")
PROGRAMS = ("gravity_gate.py", "joint_gravity.py", "joint_gate.py", "joint_response.py", "drive_followup.py",
            *DRIVE_PROGRAMS)
ROLES = {"fit": "train", "select": "validation"}
SEED, DRAWS = 184619, 20000


def _metrics(env, scores, trace, original):
    # Joint requests before compensation must follow exactly the same IK path.
    np.testing.assert_array_equal(trace[:, :2], original[:, :2])
    np.testing.assert_array_equal(trace[0, 3], original[0, 3])
    error = (trace[:, 4] - original[:, 4])*1000.
    edit = trace[:, 2]
    require(np.isfinite(trace).all() and np.max(abs(edit)) <= MAX_EDIT, "Invalid joint trace.")
    hit = int(scores[joint_gate.KEYS.index("hit")])
    cutoff = len(trace) + SWITCH
    after = env.task.status.success_tick
    later = int(after) if hit < 0 and after is not None else -1
    require((hit < 0 or after == hit) and (later < 0 or cutoff < later <= cutoff + 15)
            and bool(scores[joint_gate.KEYS.index("late_hit")]) == (later >= 0),
            "The extension changed the original success clock.")
    new = [np.mean(abs(error)), np.sqrt(np.mean(error**2)), np.mean(abs(error[:12])),
           np.mean(abs(edit - edit[0]))*1000., np.mean(abs(edit) == MAX_EDIT),
           hit >= 0 and hit + 15 > cutoff, later]
    return np.concatenate((scores, new))


def evaluate(env, source, panel):
    meta, u, q, v, z = replay._inputs(source, panel)
    role = meta["role"]
    require(role in ROLES and GROUP[meta["task"]] == ROLES[role], "Use only fitting or selection layouts.")
    base = _base(env, meta, u, q, v, z, None)
    scores, nominal = joint_gate.branch(env, base, ZERO, exact=True)
    native = _metrics(env, scores, nominal, nominal)
    settings = machines()
    result = np.broadcast_to(native, (len(settings), len(METHODS), len(KEYS))).copy()
    early = np.concatenate((nominal[:1, 3], nominal[:12, 4]))
    require(early.shape == (13, 7), "Missing initial measurements.")
    observed = np.broadcast_to(early, (len(settings), len(METHODS), *early.shape)).copy()
    fixed = np.zeros((len(settings), 7))
    updates = np.zeros((len(settings), len(nominal), 7))
    coefficients = env.model.body_gravcomp.copy()
    checks, worst = 0, 0.
    for index, factors in enumerate(settings[1:], 1):
        replay.reset_branch(env, base.record)
        with gravity(env.arm, factors) as field:
            fixed[index] = field.edit()

            def initial_pose(a, b, measured, ratio):
                return fixed[index].copy()

            for k, policy in enumerate((None, field.policy, initial_pose), 1):
                scores, trace = joint_gate.branch(env, base, ZERO, policy=policy)
                field.verify()
                result[index, k] = _metrics(env, scores, trace, nominal)
                observed[index, k, 1:] = trace[:12, 4]
                if k == 1:
                    require(not trace[:, 2].any(), "The disturbed baseline contains an edit.")
                elif k == 2:
                    np.testing.assert_array_equal(trace[0, 2], fixed[index])
                    updates[index] = trace[:, 2]
                else:
                    np.testing.assert_array_equal(trace[:, 2], np.broadcast_to(fixed[index], trace[:, 2].shape))
                    np.testing.assert_array_equal(trace[0, 4], observed[index, 2, 1])
            checks += field.verifications
            worst = max(worst, field.max_error_nm)
        np.testing.assert_array_equal(env.model.body_gravcomp, coefficients)
    require(checks == 4*(len(settings)-1) and worst <= TOLERANCE_NM and np.isfinite(result).all(),
            "Incomplete independent torque checks.")
    row = dict(scene=meta["scene"], task=meta["task"], role=role, file=source.name, source=sha(source),
               panel=sha(panel), deadline=len(u), branches=1+3*(len(settings)-1), nominal_verified=True,
               torque_checks=checks, max_error_nm=worst)
    data = {k: v for k, v in row.items() if k != "file"}
    data.update(source_file=source.name, fields=KEYS, methods=METHODS, groups=GROUPS, machines=settings,
                values=result, nominal=nominal, observed=observed, fixed_edit=fixed, oracle_edit=updates)
    return data, row


def worker(job):
    from praxis_sim.config import SimConfig, from_dict
    from praxis_sim.env import SimEnv
    cfg, source, panel, out = job
    c = from_dict(SimConfig, cfg)
    with np.load(panel, allow_pickle=False) as z:
        c.task.name = str(z["task"])
    c.scene.assets_dir = os.environ["PRAXIS_SIM_CACHE"]
    spec = c.env_config()
    spec.render = False
    with SimEnv(spec) as env:
        data, row = evaluate(env, source, panel)
    file = out / row["file"]
    temp = file.with_suffix(".partial")
    with temp.open("xb") as stream:
        np.savez_compressed(stream, **data)
    temp.replace(file)
    row["sha"] = sha(file)
    print(row["scene"], row["task"], row["branches"], row["max_error_nm"], flush=True)
    return row


def _summary(values):
    """The first two axes are layout and disturbed setting."""
    y = values[..., KEYS.index("success")].astype(bool)
    methods = {}
    for i, name in enumerate(METHODS):
        result = dict(successes=int(y[..., i].sum()), rate=float(y[..., i].mean()),
                      rescues=int((y[..., i] & ~y[..., 1]).sum()), harms=int((~y[..., i] & y[..., 1]).sum()))
        for k in ("confirmed", "continuous", "late", "late_hit", "off_table"):
            result[k] = int(values[:, :, i, KEYS.index(k)].sum())
        for k in ("pinch_mm", "object_mm", "joint_mae_mrad", "early_joint_mae_mrad", "joint_rms_mrad",
                  "edit_change_mrad", "edit_at_bound", "command_clipped", "misses", "peak_edit_mrad"):
            result[k] = float(values[:, :, i, KEYS.index(k)].mean())
        methods[name] = result
    return dict(layouts=len(y), settings=y.shape[1], cells=int(y[..., 0].size), methods=methods)


def summarize(values, tasks, draws=DRAWS):
    """Keep all twenty-four settings and methods together within each sampled layout."""
    v = np.asarray(values)
    tasks = np.asarray(tasks)
    require(len(tasks) > 0 and v.shape == (len(tasks), 25, len(METHODS), len(KEYS))
            and np.isfinite(v).all(), "Expected complete gravity cells.")
    np.testing.assert_array_equal(v[:, 0], np.broadcast_to(v[:, 0, :1], v[:, 0].shape))
    np.testing.assert_array_equal(v[:, :, 0], np.broadcast_to(v[:, :1, 0], v[:, :, 0].shape))
    v = v[:, 1:]
    summary = _summary(v)
    summary["by_task"] = {str(t): _summary(v[tasks == t]) for t in np.unique(tasks)}
    summary["by_severity"] = {str(x): _summary(v[:, i*8:i*8+8]) for i, x in enumerate(LEVELS)}
    summary["by_setting"] = [_summary(v[:, j:j+1]) for j in range(v.shape[1])]
    mean, boot = stratified(tasks, draws, np.random.default_rng(SEED))
    contrasts = {
        "native_loss": ("success", 0, 1),
        "oracle_gain": ("success", 2, 1),
        "fixed_gain": ("success", 3, 1),
        "oracle_over_fixed": ("success", 2, 3),
        "confirmed_gain": ("confirmed", 2, 1),
        "continuous_gain": ("continuous", 2, 1),
        "joint_reduction_mrad": ("joint_mae_mrad", 1, 2),
        "pinch_reduction_mm": ("pinch_mm", 1, 2),
        "object_reduction_mm": ("object_mm", 1, 2),
    }
    paired = {}
    for name, (field, i, j) in contrasts.items():
        x = v[..., KEYS.index(field)]
        delta = (x[:, :, i] - x[:, :, j]).mean(axis=1)
        paired[name] = dict(mean=float(mean @ delta), interval=np.quantile(boot @ delta, [.025, .975]).tolist())
    summary["paired"] = paired
    return summary


def report(out, rows):
    by_role = {}
    for role in ROLES:
        subset = [r for r in rows if r["role"] == role]
        values = []
        for row in subset:
            path = out / row["file"]
            require(sha(path) == row["sha"], "The gravity trial artifact changed.")
            with np.load(path, allow_pickle=False) as data:
                for field in ("scene", "role", "task", "source", "panel", "deadline"):
                    require(data[field].item() == row[field], "The saved layout identity changed.")
                for key, ref in (("methods", METHODS), ("fields", KEYS), ("machines", machines())):
                    np.testing.assert_array_equal(data[key], ref)
                values.append(data["values"])
        by_role[role] = summarize(values, [r["task"] for r in subset])
    primary = by_role["fit"]["paired"]
    checks = {key: primary[key]["interval"][0] > 0. for key in
              ("native_loss", "oracle_gain", "joint_reduction_mrad", "pinch_reduction_mm")}
    return by_role, dict(passed=all(checks.values()), checks=checks)


def run(runs, dest, workers=12):
    import mujoco
    runs, dest = Path(runs), Path(dest)
    require(not any(os.environ.get(k) for k in ("SLURM_JOB_GPUS", "SLURM_STEP_GPUS"))
            and 0 < workers <= int(os.environ.get("SLURM_CPUS_PER_TASK", workers)),
            "Use a CPU allocation with adequate workers.")
    settings = runs / "option-b-capture-v2/settings.json"
    require(sha(settings) == replay.SETTINGS_SHA, "The simulator settings changed.")
    cfg = json.loads(settings.read_text())["config"]
    panel = runs / "contact-fit-v1"
    jobs = replay._jobs(runs, panel)
    require(len(jobs) == 136, "The fitting and selection layouts must be complete.")
    dest.mkdir(parents=True, exist_ok=False)
    work = [(cfg, src, file, dest) for src, file in jobs]
    if workers == 1:
        rows = list(map(worker, work))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(worker, work))
    require(len({r["scene"] for r in rows}) == 136 and sum(r["role"] == "fit" for r in rows) == 120
            and sum(r["role"] == "select" for r in rows) == 16, "Unexpected layouts or split.")
    summary, gate = report(dest, rows)
    manifest = dict(format=FORMAT, source=sha(runs / "contact-scenes-v1/complete.json"),
                    panel=sha(panel / "complete.json"), settings=sha(settings), job=os.environ.get("SLURM_JOB_ID"),
                    programs={name: sha(HERE / name) for name in PROGRAMS}, switch=SWITCH, extra=15,
                    versions=dict(python=sys.version.split()[0], numpy=np.__version__, mujoco=mujoco.__version__),
                    methods=METHODS, fields=KEYS, machines=machines().tolist(), groups=GROUPS, signs=SIGNS, levels=LEVELS,
                    layouts=len(rows), nominal_verified=len(rows), branches=sum(r["branches"] for r in rows),
                    torque_checks=sum(r["torque_checks"] for r in rows), max_error_nm=max(r["max_error_nm"] for r in rows),
                    summary=summary, gate=gate, draws=DRAWS, seed=SEED, rows=rows,
                    notes=["Each layout has one exact native replay. The reference repeats across all comparisons.",
                           "Values use axes setting, method and metric. Row zero uses ordinary compensation.",
                           "The fixed control repeats the tick-21 oracle edit. The oracle recomputes it at each tick.",
                           "The simulator uses the original task deadline and holds the final request for fifteen more ticks.",
                           "Late marks successes needing extension for confirmation. Late hit means first success after the cutoff.",
                           "Rescues and harms use the disturbed method as the reference.",
                           "The fitting gate requires positive lower bounds on four paired differences.",
                           "Intervals resample layouts within task and condition on all twenty-four fixed disturbances.",
                           "Selection results provide a separate check."])
    pending = dest / "complete.partial"
    pending.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    pending.replace(dest / "complete.json")
    print("Gate", gate, "verified torques", manifest["torque_checks"], flush=True)
    return manifest


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runs", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--workers", type=int, default=12)
    run(**vars(cli.parse_args()))
