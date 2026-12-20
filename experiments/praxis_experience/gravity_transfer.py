"""Validate sealed servo estimators under changes to gravity compensation.

Practice seals one estimate from each previous movement. Prepare seals local
estimates after twelve responses on each development layout. Evaluate measures
the next movements and task outcomes under the original recorded requests.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import platform
import sys

import numpy as np

import gravity_gate as gate
import joint_gate
import joint_identify as physical
import joint_scores as audit
from drive_followup import _base
from drive_trials import HERE, SWITCH, replay, sha
from joint_gravity import GROUPS, LEVELS, TOLERANCE_NM, gravity, machines
from joint_response import ZERO, controller, inverse, require
from joint_rollout import local
from joint_schedule import LOCK, MIX
from paired_layouts import stratified

FORMAT = "gravity-transfer-v1"
H = 12
STARTS = (SWITCH, 69)
ESTIMATORS = ("gru", "mixture", "physical")
LOCAL = tuple("local_" + k for k in ESTIMATORS)
PREDICTORS = ("original", *ESTIMATORS, "wrong", "wrong_mixture", "wrong_physical", *LOCAL)
METHODS = (*PREDICTORS, "gravity_oracle", "fixed_pose")
PROGRAMS = ("gravity_transfer.py", "joint_identify.py", "joint_mixture.py", "joint_model.py",
            "joint_schedule.py", "joint_rollout.py", "joint_scores.py", "opening_probe.py",
            "joint_probes.py", "lock_joint.py", "joint_choose.py", "JOINT_TRANSFER.md", *gate.PROGRAMS)
NOISE = .001
SEED, DRAWS = 608342, 20000
ATOL = np.array([1.e-7, 1.e-5])


def programs():
    return {k: sha(HERE / k) for k in PROGRAMS}


def _lock(base):
    folder, mix = base / "joint-locked-v1", base / "joint-mixture-followup-v2"
    record = audit.read(folder / "locked.json", LOCK)
    ref = audit.read(mix / "complete.json", MIX)
    audit.codes(record["code"])
    audit.codes(ref["programs"])
    require(ref["lock"] == LOCK and ref["code"] == sha(HERE / "joint_mixture.py")
            and sha(base / "fit-joint-cpu/complete.json") == record["models"]
            and sha(folder / "estimates.npz") == record["sha"] and sha(mix / "source.npz") == ref["source"],
            "The estimator, practice archive or locked assignments changed.")
    with np.load(folder / "estimates.npz", allow_pickle=False) as a, \
            np.load(mix / "source.npz", allow_pickle=False) as b:
        for z in (a, b):
            np.testing.assert_array_equal(z["assignments"], audit.assignment())
        # The ordinary arm and its post-command noise are common to both experiments.
        original = np.stack([a["gru"][:, 0], b["mixture"][:, 0], a["physical"][:, 0]], axis=1)
    require(record["seed"] == 718533 and record["local_noise_seed"] == 718536
            and record["sources"] == [s for role, _, s in replay.plan() if role == "practice"]
            and record["targets"] == [s for role, _, s in replay.plan() if role == "test"],
            "The practice or development schedule changed.")
    return record, original


def _parity(ordinary, reference):
    require(ordinary.shape == reference.shape == (24, 3, 2, 7), "Incomplete ordinary practice comparison.")
    drift = np.max(abs(ordinary - reference), axis=(0, 3))
    require(np.all(drift <= ATOL), f"Ordinary estimates exceed the locked tolerance {drift.tolist()}.")
    return {k: dict(offset_rad=float(d[0]), damping_fraction=float(d[1]))
            for k, d in zip(ESTIMATORS, drift, strict=True)}


def _jobs(runs, role):
    if role == "practice":
        from opening_probe import jobs
        entries, _ = jobs(runs, ["practice"])
        pairs = [(runs / "contact-scenes-v1" / r["file"], runs / r["panel"] / r["file"])
                 for r in sorted(entries, key=lambda r: r["scene"])]
    else:
        require(role == "test", "Use practice or development layouts.")
        pairs = replay._jobs(runs, runs / "contact-test-v1")
    wanted = [(t, s) for r, t, s in replay.plan() if r == role]
    require(len(pairs) == len(wanted) == (24 if role == "practice" else 54), "Incomplete archive.")
    for (src, panel), (task, scene) in zip(pairs, wanted, strict=True):
        require(src.name == panel.name == replay.filename(role, task, scene), "The archived layout order changed.")
    return pairs


def _env(cfg, task):
    from praxis_sim.config import SimConfig, from_dict
    from praxis_sim.env import SimEnv
    c = from_dict(SimConfig, cfg)
    c.task.name = task
    c.scene.assets_dir = os.environ["PRAXIS_SIM_CACHE"]
    spec = c.env_config()
    spec.render = False
    return SimEnv(spec)


def _identity(src, panel, role):
    with np.load(panel, allow_pickle=False) as z:
        scene, task = int(z["scene"]), str(z["task"])
        digest = sha(src)
        require(str(z["source"]) == digest and (role, task, scene) in set(replay.plan())
                and src.name == panel.name == replay.filename(role, task, scene), "Unexpected source identity.")
    return dict(scene=scene, task=task, role=role, source=digest, panel=sha(panel), file=src.name)


def measure(env, source, panel, row):
    """Use the first twelve post-switch actions and their physical responses only."""
    end = SWITCH + H
    with np.load(source, allow_pickle=False) as f:
        meta = json.loads(str(f["metadata"]))
        require(all(meta[k] == row[k] for k in ("scene", "task", "role"))
                and meta["world"] == 0 and meta["method"] == "native", "Unexpected archived episode.")
        u = f["original"][:end]
        q, v = f["qpos"][:end+1], f["qvel"][:end+1]
        require(u.shape == (end, 13) and np.isfinite(u).all(), "Missing first motion.")
        np.testing.assert_array_equal(u, f["physical"][:end])
    with np.load(panel, allow_pickle=False) as f:
        require(f["tick"][0] == SWITCH, "Unexpected first panel tick.")
        p = f["requested"][0, 0]
        np.testing.assert_array_equal(u[SWITCH:].astype(p.dtype), p)
    obs = env.reset(meta["scene"])
    require((env.prompt, env.task.name) == (meta["prompt"], meta["task"]), "Task or prompt changed.")
    replay._match_state(env, obs, 0, q, v)
    for t, cmd in enumerate(u[:SWITCH], 1):
        obs = env.step(cmd[:12], float(cmd[12]))
        replay._match_state(env, obs, t, q, v)
    prefix = replay.snapshot(env)
    readings = []
    worst = 0.
    for i, factors in enumerate(machines()):
        replay.reset_branch(env, prefix)
        with gravity(env.arm, factors) as field, controller(env.arm) as records:
            for t, cmd in enumerate(u[SWITCH:], SWITCH + 1):
                obs = env.step(cmd[:12], float(cmd[12]))
                require(obs.tick == t and not env.arm.bad_rows, "Invalid initial movement.")
                if i == 0:
                    replay._match_state(env, obs, t, q, v)
            field.verify()
            worst = max(worst, field.max_error_nm)
        a, b, edit, before, after, _ = map(np.stack, zip(*records, strict=True))
        require(len(records) == H and not edit.any(), "The first movement must remain unedited.")
        np.testing.assert_array_equal(a[1:], b[:-1])
        np.testing.assert_array_equal(before[1:], after[:-1])
        if i == 0:
            command = np.vstack((a[:1], b))
        np.testing.assert_array_equal(command, np.vstack((a[:1], b)))
        readings.append(np.vstack((before[:1], after)))
        np.testing.assert_array_equal(readings[0][0], readings[-1][0])
    return command, np.stack(readings), worst


def _measure_worker(job):
    cfg, role, src, panel = job
    row = _identity(src, panel, role)
    with _env(cfg, row["task"]) as env:
        command, observed, worst = measure(env, src, panel, row)
    return dict(row, max_error_nm=worst), command, observed


def _sensor(observed, seed):
    sensor = observed.copy()
    sensor[..., 1:, :] += np.random.default_rng(seed).normal(size=sensor[..., 1:, :].shape)*NOISE
    return sensor


def _estimate(base, command, sensor):
    import torch
    import scipy
    import joint_mixture as mixture
    import joint_model as model
    require(NOISE == model.NOISE == mixture.NOISE == physical.NOISE, "Observation noise changed.")
    torch.set_num_threads(1)
    nets = model.load(base / "fit-joint-cpu", "gru")
    u = np.broadcast_to(command[:, None], sensor.shape).copy()
    theta = np.stack([model.infer(nets, u, sensor), mixture.infer(u, sensor), physical.infer(u, sensor)], axis=2)
    require(theta.shape == (len(u), 25, 3, 2, 7) and np.isfinite(theta).all(), "Invalid estimates.")
    return theta, dict(torch=str(torch.__version__), scipy=scipy.__version__)


def _assign(bank, current, assignment, mismatch):
    """Reuse each assigned motion across estimators and preserve its layout in the mismatch control."""
    shift = np.asarray(mismatch)
    require(bank.shape == (24, 25, 3, 2, 7) and current.shape == (54, 25, 3, 2, 7)
            and shift.shape == (25,) and shift[0] == 1 and sorted(shift[1:]) == list(range(1, 25))
            and (shift != np.arange(25)).all(), "Invalid transfer controls.")
    np.testing.assert_array_equal(assignment, audit.assignment())
    assigned = bank[assignment, np.arange(25)]
    wrong = bank[assignment, shift]
    return np.concatenate([np.zeros_like(assigned[:, :, :1]), assigned, wrong, current], axis=2)


def _forecast(command, observed, demand, theta, ratio):
    """Score open-loop forecasts and edits on the common uncorrected physical path."""
    require(command.shape == observed.shape and command.shape == (len(demand)+1, 7) and len(demand) >= H
            and theta.shape == (len(PREDICTORS), 2, 7) and not theta[0].any(), "Incomplete movement arrays.")
    mae = np.full((len(METHODS), len(STARTS)), np.nan)
    edits = np.full_like(mae, np.nan)
    status = "short"
    motion_delta = posture_delta = None
    for w, tick in enumerate(STARTS):
        first = tick - SWITCH
        if len(demand) < first + H:
            continue
        q, y = command[first:first+H+1], observed[first:first+H+1]
        steps = np.diff(q, axis=0)
        if w:
            delta = steps - np.diff(command[:H+1], axis=0)
            motion_delta = float(abs(delta).mean()*1000.)
            posture_delta = float(abs(y[0]-observed[0]).mean()*1000.)
            # Flag a held or repeated request explicitly. Keep the task outcome in every case.
            if np.max(abs(steps)) <= 1.e-8 or np.max(abs(delta)) <= 1.e-8:
                status = "held_or_repeated"
                continue
            status = "distinct"
        truth = demand[first:first+H]
        for j, name in enumerate(METHODS):
            if w == 0 and name in LOCAL:
                continue
            if name == "gravity_oracle":
                predicted_edit = truth
            elif name == "fixed_pose":
                predicted_edit = demand[0]
            else:
                prediction = physical.predict(q, y[0], theta[j])
                mae[j, w] = np.abs(prediction-y[1:]).mean()*1000.
                predicted_edit = inverse(theta[j], steps, ratio)
            edits[j, w] = np.abs(predicted_edit-truth).mean()*1000.
    return mae, edits, status, motion_delta, posture_delta


def trial(env, source, panel, row, command, clean, theta):
    """Keep all controllers active through the terminal hold after the recorded cutoff."""
    meta, u, q, v, z = replay._inputs(source, panel)
    require(meta["role"] == "test" and all(meta[k] == row[k] for k in ("scene", "role", "task"))
            and row["source"] == sha(source) and row["panel"] == sha(panel), "Development layout changed.")
    base = _base(env, meta, u, q, v, z, None)
    K, M, T = len(machines()), len(METHODS), len(u)-SWITCH
    require(command.shape == (13, 7) and clean.shape == (K, 13, 7)
            and theta.shape == (K, len(PREDICTORS), 2, 7) and np.isfinite(theta).all(),
            "Incomplete sealed measurements or estimators.")
    values = np.empty((K, M, len(gate.KEYS)))
    measured = np.empty((K, T+1, 7))
    demand = np.empty((K, T, 7))
    mae = np.empty((K, M, len(STARTS)))
    edits = np.empty_like(mae)
    shifts = []
    coefficients = env.model.body_gravcomp.copy()
    ratio = env.arm.kv_over_kp.copy()
    checks, worst = 0, 0.
    for i, factors in enumerate(machines()):
        replay.reset_branch(env, base.record)
        with gravity(env.arm, factors) as field:
            initial = field.edit()
            missing = []

            def unchanged(a, b, observed, ratio):
                missing.append(field.edit())
                return np.zeros_like(a)

            def fixed(a, b, observed, ratio):
                return initial.copy()

            for j, name in enumerate(METHODS):
                estimate = theta[i, j] if name in PREDICTORS else ZERO
                policy = {"original": unchanged, "gravity_oracle": field.policy, "fixed_pose": fixed}.get(name)
                if name in LOCAL:
                    policy = local(estimate, command, clean[i])
                exact = i == j == 0
                scores, trace = joint_gate.branch(env, base, ZERO, estimate, policy=policy, exact=exact)
                field.verify()
                if exact:
                    nominal = trace
                    requests = np.vstack((trace[:1, 0], trace[:, 1]))
                    np.testing.assert_array_equal(command, requests[:H+1])
                values[i, j] = gate._metrics(env, scores, trace, nominal)
                if name in LOCAL or name == "original":
                    np.testing.assert_array_equal(trace[:H, 4], clean[i, 1:])
                    np.testing.assert_array_equal(trace[0, 3], clean[i, 0])
                    require(not trace[:H, 2].any(), "The local calibration prefix contains an edit.")
                if name == "original":
                    require(len(missing) == T+15 and not trace[:, 2].any(), "Invalid unchanged branch.")
                    demand[i] = np.stack(missing[:T])
                    measured[i] = np.vstack((trace[:1, 3], trace[:, 4]))
                    np.testing.assert_array_equal(initial, demand[i, 0])
                    mae[i], edits[i], status, delta, shift = _forecast(
                        requests, measured[i], demand[i], theta[i], ratio)
                    if i == 0:
                        movement, motion_delta = status, delta
                    require(movement == status and motion_delta == delta, "Forecast requests changed.")
                    shifts.append(shift)
                elif name == "gravity_oracle":
                    np.testing.assert_array_equal(trace[0, 2], initial)
                    first_response = trace[0, 4]
                elif name == "fixed_pose":
                    np.testing.assert_array_equal(trace[:, 2], np.broadcast_to(initial, (T, 7)))
                    np.testing.assert_array_equal(trace[0, 4], first_response)
                if i == 0 and name in ("gravity_oracle", "fixed_pose"):
                    np.testing.assert_array_equal(values[i, j], values[0, 0])
            checks += field.verifications
            worst = max(worst, field.max_error_nm)
        np.testing.assert_array_equal(env.model.body_gravcomp, coefficients)
    require(checks == K*(M+1) and worst <= TOLERANCE_NM and np.isfinite(values).all(),
            "Incomplete branch measurements or gravity torque checks.")
    result = dict(row, deadline=len(u), branches=K*M, nominal_verified=True, torque_checks=checks,
                  max_error_nm=worst, second=movement, motion_delta_mrad=motion_delta,
                  posture_delta_mrad=None if shifts[0] is None else float(np.mean(shifts[1:])))
    data = {k: row[k] for k in ("task", "scene", "role", "source", "panel")}
    data.update(fields=gate.KEYS, methods=METHODS, machines=machines(), starts=STARTS,
                deadline=len(u), second=movement, values=values, requests=requests, observed=measured,
                demand=demand, ratio=ratio, forecast_mae_mrad=mae, inverse_mae_mrad=edits,
                forecast_valid=np.isfinite(mae), inverse_valid=np.isfinite(edits))
    return data, result


def _trial_worker(job):
    cfg, source, panel, dest, row, command, clean, theta = job
    require(_identity(source, panel, "test") == {k: row[k] for k in
            ("scene", "task", "role", "source", "panel", "file")}, "Prepared and replayed identities differ.")
    with _env(cfg, row["task"]) as env:
        data, report = trial(env, source, panel, row, command, clean, theta)
    path = dest / source.name
    partial = path.with_suffix(".partial")
    with partial.open("xb") as f:
        np.savez_compressed(f, **data)
    partial.replace(path)
    print(row["scene"], report["second"], report["branches"], flush=True)
    return dict(report, sha=sha(path))


def _group(values, mae, edits):
    y = values[..., gate.KEYS.index("success")].astype(bool)
    methods = {}
    for i, name in enumerate(METHODS):
        stats = dict(successes=int(y[..., i].sum()), rate=float(y[..., i].mean()),
                     rescues=int((y[..., i] & ~y[..., 0]).sum()), harms=int((~y[..., i] & y[..., 0]).sum()))
        for key in ("confirmed", "continuous", "late", "late_hit", "off_table"):
            stats[key] = int(values[..., i, gate.KEYS.index(key)].sum())
        for key in ("pinch_mm", "object_mm", "joint_mae_mrad", "early_joint_mae_mrad",
                    "command_clipped", "peak_edit_mrad", "edit_at_bound"):
            stats[key] = float(values[..., i, gate.KEYS.index(key)].mean())
        for label, array in (("forecast", mae), ("inverse", edits)):
            for w, tick in enumerate(STARTS):
                error = array[..., i, w]
                available = error[np.isfinite(error)]
                stats[f"{label}_{tick}"] = dict(cells=len(available),
                    mae_mrad=float(available.mean()) if len(available) else None)
        methods[name] = stats
    return dict(layouts=len(y), cells=int(y[..., 0].size), methods=methods)


def _paired(tasks, values, mae, edits, draws):
    rng = np.random.default_rng(SEED)
    cache = {}

    def paired(delta):
        ok = np.isfinite(delta).all(axis=1)
        require(np.array_equal(ok, np.isfinite(delta).any(axis=1)), "Partial settings in a paired contrast.")
        if not ok.any():
            return None
        key = ok.tobytes()
        if key not in cache:
            mean, boot = stratified(tasks[ok], draws, rng)
            # Keep every available layout equally weighted, including short-window subsets.
            cache[key] = boot / mean / ok.sum()
        average = delta[ok].mean(axis=1)
        return dict(layouts=len(average), mean=float(average.mean()),
                    interval=np.quantile(cache[key] @ average, [.025, .975]).tolist())

    contrasts = [(method, "original") for method in METHODS[1:]]
    contrasts += [("gru", k) for k in ("mixture", "physical", "wrong", "local_gru", "local_mixture", "fixed_pose")]
    contrasts += [("local_gru", k) for k in ("local_mixture", "mixture", "local_physical")]
    contrasts += [("mixture", "wrong_mixture"), ("physical", "wrong_physical"), ("mixture", "local_mixture"),
                  ("gravity_oracle", "fixed_pose")]
    result = {}
    for a, b in contrasts:
        i, j = METHODS.index(a), METHODS.index(b)
        contrast = {}
        for field in ("success", "confirmed", "continuous", "pinch_mm", "object_mm", "joint_mae_mrad"):
            delta = values[..., i, gate.KEYS.index(field)] - values[..., j, gate.KEYS.index(field)]
            if field in ("success", "confirmed", "continuous"):
                contrast[field] = dict(**paired(delta), rescues=int((delta > 0).sum()), harms=int((delta < 0).sum()))
            else:
                contrast[field+"_reduction"] = paired(-delta)
        for label, array in (("forecast", mae), ("inverse", edits)):
            for w, tick in enumerate(STARTS):
                contrast[f"{label}_{tick}_reduction_mrad"] = paired(array[..., j, w] - array[..., i, w])
        result[f"{a}_vs_{b}"] = contrast
    return result


def summarize(values, mae, edits, tasks, second, draws=DRAWS):
    tasks, second = np.asarray(tasks), np.asarray(second)
    sizes = (len(tasks), 25, len(METHODS))
    require(len(tasks) and values.shape == (*sizes, len(gate.KEYS)) and np.isfinite(values).all()
            and mae.shape == edits.shape == (*sizes, 2) and second.shape == tasks.shape
            and set(second) <= {"short", "distinct", "held_or_repeated"}, "Incomplete paired evaluation.")
    for i, name in enumerate(METHODS):
        for w in range(2):
            valid = np.ones(len(tasks), bool) if w == 0 else second == "distinct"
            valid = np.broadcast_to(valid[:, None], (len(tasks), 25)) & (w != 0 or name not in LOCAL)
            np.testing.assert_array_equal(np.isfinite(edits[:, :, i, w]), valid)
            np.testing.assert_array_equal(np.isfinite(mae[:, :, i, w]), valid & (name in PREDICTORS))
    arrays = values, mae, edits
    changed = tuple(x[:, 1:] for x in arrays)
    ordinary = tuple(x[:, :1] for x in arrays)
    return dict(changed=_group(*changed), ordinary=_group(*ordinary),
                second={name: int(np.sum(second == name)) for name in ("short", "held_or_repeated", "distinct")},
                by_task={str(t): _group(*(x[tasks == t] for x in changed)) for t in np.unique(tasks)},
                by_severity={str(level): _group(*(x[:, j*8:j*8+8] for x in changed))
                             for j, level in enumerate(LEVELS)},
                paired=_paired(tasks, *changed, draws), ordinary_paired=_paired(tasks, *ordinary, draws))


def _report(out, rows):
    values, forecasts, edits = [], [], []
    for row in rows:
        path = out / row["file"]
        require(sha(path) == row["sha"], "Changed evaluation file.")
        with np.load(path, allow_pickle=False) as z:
            for k in ("scene", "task", "role", "source", "panel", "deadline", "second"):
                require(z[k].item() == row[k], "Invalid evaluation identity.")
            for k, ref in (("fields", gate.KEYS), ("methods", METHODS), ("machines", machines()), ("starts", STARTS)):
                np.testing.assert_array_equal(z[k], ref)
            values.append(z["values"])
            forecasts.append(z["forecast_mae_mrad"])
            edits.append(z["inverse_mae_mrad"])
    return summarize(np.stack(values), np.stack(forecasts), np.stack(edits),
                     [r["task"] for r in rows], [r["second"] for r in rows])


def _pool(worker, jobs, workers):
    if workers == 1:
        return list(map(worker, jobs))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(worker, jobs))


def _setup(runs, dest, stage, workers):
    import mujoco
    require(__debug__ and not any(os.environ.get(k) for k in ("SLURM_JOB_GPUS", "SLURM_STEP_GPUS"))
            and 0 < workers <= int(os.environ.get("SLURM_CPUS_PER_TASK", workers)),
            "Use a CPU allocation with adequate workers and enabled assertions.")
    require(not dest.exists(), "Choose a fresh output directory.")
    role = "practice" if stage == "practice" else "test"
    settings = runs / "option-b-capture-v2/settings.json"
    cfg = audit.read(settings, replay.SETTINGS_SHA)["config"]
    versions = dict(python=sys.version.split()[0], platform=platform.system(), arch=platform.machine(),
                    numpy=np.__version__, mujoco=mujoco.__version__)
    info = dict(format=FORMAT, stage=stage, role=role, programs=programs(), settings=replay.SETTINGS_SHA,
                source=sha(runs / "contact-scenes-v1/complete.json"), panel=sha(runs / f"contact-{role}-v1/complete.json"),
                lock=LOCK, mixture=MIX, machines=machines().tolist(), groups=GROUPS, starts=STARTS, horizon=H,
                job=os.environ.get("SLURM_JOB_ID"), versions=versions)
    return cfg, info


def _write(dest, info, **arrays):
    if arrays:
        dest.mkdir(parents=True, exist_ok=False)
        path = dest / "estimates.npz"
        with path.open("xb") as f:
            np.savez_compressed(f, **arrays)
        info["estimates"] = sha(path)
    partial = dest / "complete.partial"
    with partial.open("x") as f:
        json.dump(info, f, sort_keys=True, allow_nan=False, indent=2)
        f.write("\n")
    path = dest / "complete.json"
    partial.replace(path)
    print(sha(path), flush=True)
    return info


def _sealed(folder, expected, stage, context):
    info = audit.read(folder / "complete.json", expected)
    for k in ("format", "source", "programs", "settings", "lock", "mixture", "machines", "versions"):
        require(info[k] == context[k], f"The sealed {k} changed.")
    require(info["stage"] == stage and sha(folder / "estimates.npz") == info["estimates"]
            and tuple(info["methods"]) == (ESTIMATORS if stage == "practice" else PREDICTORS)
            and tuple(info["starts"]) == STARTS and info["horizon"] == H, "Sealed stage mismatch.")
    if stage == "prepare":
        require(info["panel"] == context["panel"], "The development panel changed.")
    with np.load(folder / "estimates.npz", allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    np.testing.assert_array_equal(data["assignments"], audit.assignment())
    np.testing.assert_array_equal(data["sensor"], _sensor(data["observed"], info["noise_seed"]))
    np.testing.assert_array_equal(data["scene"], [r["scene"] for r in info["rows"]])
    require([r["scene"] for r in info["rows"]] == [s for r, _, s in replay.plan() if r == info["role"]],
            "The sealed scene order changed.")
    return info, data


def _collect(runs, base, dest, workers, practice=None, expected=None):
    stage = "practice" if practice is None else "prepare"
    cfg, info = _setup(runs, dest, stage, workers)
    record, original = _lock(base)
    if practice is not None:
        bank, data = _sealed(practice, expected, "practice", info)
        require(bank["models"] == record["models"] and bank["panel"] == sha(runs / "contact-practice-v1/complete.json"),
                "The models or source of the sealed practice bank changed.")
        info.update(practice=expected, practice_estimates=bank["estimates"], practice_scenes=record["sources"])
    pairs = _jobs(runs, info["role"])
    jobs = [(cfg, info["role"], *pair) for pair in pairs]
    rows, command, observed = zip(*_pool(_measure_worker, jobs, workers), strict=True)
    scene = [r["scene"] for r in rows]
    require(scene == record["sources" if practice is None else "targets"], "Unexpected measurement order.")
    seed = record["seed"] + 1 if practice is None else record["local_noise_seed"]
    command, observed = np.stack(command), np.stack(observed)
    sensor = _sensor(observed, seed)
    estimates, versions = _estimate(base, command, sensor)
    assignment = audit.assignment()
    if practice is None:
        theta = estimates
        info.update(methods=ESTIMATORS, ordinary_max_difference=_parity(theta[:, 0], original),
                    ordinary_max_tolerance=ATOL.tolist())
    else:
        theta = _assign(data["theta"], estimates, assignment, record["mismatch"])
        info.update(methods=PREDICTORS, mismatch=record["mismatch"])
        require(versions == bank["inference"], "The estimator runtime changed across stages.")
    info.update(noise_seed=seed, noise_sd_rad=NOISE, rows=rows, layouts=len(rows), inference=versions,
                models=record["models"], measurements=len(rows)*25,
                notes=["Each observation starts with the exact initial reading and twelve noisy responses.",
                       "Each estimator receives the same command and sensor arrays.",
                       "The assignment matrix carries source layout indices across all three estimators.",
                       "Each mismatch control keeps the assigned source layout and changes the arm setting."])
    return _write(dest, info, command=command, observed=observed, sensor=sensor, theta=theta,
                  scene=scene, assignments=assignment)


def practice(runs, base, dest, workers=12):
    return _collect(runs, base, dest, workers)


def prepare(runs, base, practice, dest, expected, workers=12):
    return _collect(runs, base, dest, workers, practice, expected)


def evaluate(runs, prepared, dest, expected, workers=12):
    cfg, info = _setup(runs, dest, "evaluate", workers)
    seal, data = _sealed(prepared, expected, "prepare", info)
    pairs = _jobs(runs, "test")
    jobs = [(cfg, *pair, dest, row, u, y, theta) for pair, row, u, y, theta in zip(
        pairs, seal["rows"], data["command"], data["observed"], data["theta"], strict=True)]
    dest.mkdir(parents=True, exist_ok=False)
    rows = _pool(_trial_worker, jobs, workers)
    require(len(rows) == len({r["scene"] for r in rows}) == 54, "Incomplete development panel.")
    summary = _report(dest, rows)
    info.update(prepared=expected, prepared_estimates=seal["estimates"], practice=seal["practice"],
                models=seal["models"], methods=METHODS, fields=gate.KEYS, rows=rows, summary=summary,
                draws=DRAWS, seed=SEED, extra=15, layouts=len(rows), branches=sum(r["branches"] for r in rows),
                torque_checks=sum(r["torque_checks"] for r in rows), max_error_nm=max(r["max_error_nm"] for r in rows),
                notes=["Each gravity change starts at tick 21 and persists through the terminal hold.",
                       "Original applies zero edits. Ordinary uses the unchanged machine with every controller.",
                       "Each local controller first acts after twelve unedited responses.",
                       "The second forecast starts at tick 69 on the same unedited physical path.",
                       "Forecast errors use true starting angles and the next twelve measured angles.",
                       "Inverse errors compare requested edits with instantaneous missing support on the unedited path.",
                       "Unavailable windows carry explicit masks. All layouts enter the behavioral comparison.",
                       "Each task uses its original cutoff and fifteen extra ticks to check retention.",
                       "Positive paired values denote higher success or smaller errors for the first method.",
                       "Intervals resample layouts within task and condition on the practice bank and fixed settings."])
    print(json.dumps(summary["second"]), flush=True)
    return _write(dest, info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    for function, paths in ((practice, ("runs", "base", "dest")), (prepare, ("runs", "base", "practice", "dest")),
                            (evaluate, ("runs", "prepared", "dest"))):
        p = sub.add_parser(function.__name__)
        for key in paths:
            p.add_argument(key, type=Path)
        if function != practice:
            p.add_argument("--expected", required=True)
        p.add_argument("--workers", type=int, default=12)
        p.set_defaults(func=function)
    args = vars(parser.parse_args())
    args.pop("func")(**args)
