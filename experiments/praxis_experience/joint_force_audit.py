"""Measure actuator saturation during the 120 nominal fitting trajectories.

For each solver step, r is the nominal servo torque before the force clamp,
s is the clamped torque and d is the missing gravity support at that pose.
Let C clamp a torque to its actuator limits. The desired torque is s + d.
The smallest possible residual at this pose is s + d - C(s + d). The
residual from adding support before the force clamp is s + d - C(r + d).
The tick controller holds the first support estimate for 34 solver steps.
All comparisons use the same states along the unmodified trajectory.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
from unittest.mock import patch

import numpy as np

from drive_trials import HERE, SWITCH, replay, sha
from joint_gravity import groups, machines, GROUPS, LEVELS
from joint_response import MAX_EDIT, require

GATE = "4a64d4c6f2affaf9aa294e77dd868e6c5b09b29db08c47679a29f6cc873edaa6"
FORMAT = "joint-force-audit-v1"
SUBSTEPS = 34
TOLERANCE_NM = 1.e-9
ERRORS = ("missing", "tick_residual", "substep_residual", "timing_only", "force_clamp_only", "minimum")
RATES = ("nominal_saturation", "unreachable", "tick_position_clamp", "substep_position_clamp", "edit_at_limit")


def _inputs(runs, settings):
    manifest = runs / "gravity-gate-v1/complete.json"
    require(sha(manifest) == GATE, "The fitting gate manifest changed.")
    gate = json.loads(manifest.read_text())
    require(gate["format"] == "gravity-gate-v1" and gate["switch"] == SWITCH
            and not gate["gate"]["passed"] and gate["settings"] == replay.SETTINGS_SHA == sha(settings)
            and gate["panel"] == sha(runs / "contact-fit-v1/complete.json")
            and gate["source"] == sha(runs / "contact-scenes-v1/complete.json"),
            "Unexpected calibration gate, archived panel or simulator configuration.")
    np.testing.assert_array_equal(gate["machines"], machines())
    for k, digest in gate["programs"].items():
        require(Path(k).name == k and sha(HERE / k) == digest, f"Changed gate program {k}.")
    wanted = [(s, t) for r, t, s in replay.plan() if r == "fit"]
    rows = [r for r in gate["rows"] if r["role"] == "fit"]
    require(len(rows) == 120 and [(r["scene"], r["task"]) for r in rows] == wanted,
            "The 120 fitting layouts must appear once each in their original order.")
    for r in rows:
        name = replay.filename("fit", r["task"], r["scene"])
        require(r["file"] == name and r["nominal_verified"]
                and sha(runs / "contact-scenes-v1" / name) == r["source"]
                and sha(runs / "contact-fit-v1" / name) == r["panel"]
                and sha(runs / "gravity-gate-v1" / name) == r["sha"], f"Changed fitting layout {name}.")
    return gate, rows


def moments(raw, applied, position, components, gain, limits, controls, n=SUBSTEPS):
    """Return within-layout means over substeps for each setting and joint."""
    steps = len(raw)
    require(steps > 0 and n > 0 and steps % n == 0 and raw.shape == position.shape == applied.shape == (steps, 7)
            and components.shape == (steps, 3, 15) and gain.shape == (7,) and np.all(gain > 0.)
            and limits.shape == controls.shape == (7, 2)
            and all(np.isfinite(x).all() for x in (raw, applied, position, components, gain, limits, controls)),
            "Incomplete or nonfinite torque observations.")
    lo, hi = limits.T
    a, b = controls.T
    require(np.all(lo < hi) and np.all(a < b), "Invalid actuator limits.")
    discrepancy = float(np.max(abs(np.clip(raw, lo, hi)-applied)))
    require(discrepancy <= TOLERANCE_NM, "The reconstructed nominal force differs from MuJoCo.")
    saturation = ((applied <= lo+1.e-10) | (applied >= hi-1.e-10)).any(axis=-1)
    rows = {name: [] for name in ("arm_mse_nm2", "finger_mse_nm2", "finger_peak_nm", "rates",
                                  "max_missing_nm", "joint_unreachable")}
    for weights in 1.-machines()[1:]:
        support = weights @ components
        arm, fingers = support[:, :7], support[:, 7:]
        held = np.repeat(arm[::n], n, axis=0)

        def residual(request):
            edit = np.clip(request/gain, -MAX_EDIT, MAX_EDIT)
            target = position + edit
            added = gain*(np.clip(target, a, b)-np.clip(position, a, b))
            error = applied + arm - np.clip(raw+added, lo, hi)
            return error, ((target < a) | (target > b)).any(axis=1)

        tick, tick_clamp = residual(held)
        substep, sub_clamp = residual(arm)
        clip = applied + arm - np.clip(raw+arm, lo, hi)
        minimum = applied + arm - np.clip(applied+arm, lo, hi)
        unreachable = abs(minimum) > TOLERANCE_NM
        errors = (arm, tick, substep, arm-held, clip, minimum)
        rates = (saturation, unreachable.any(axis=1), tick_clamp, sub_clamp, (abs(arm/gain) >= MAX_EDIT).any(axis=1))
        rows["arm_mse_nm2"].append([np.mean(x*x, axis=0) for x in errors])
        rows["finger_mse_nm2"].append(np.mean(fingers*fingers, axis=0))
        rows["finger_peak_nm"].append(abs(fingers).max(axis=0))
        rows["rates"].append([x.mean() for x in rates])
        rows["max_missing_nm"].append(abs(arm).max(axis=0))
        rows["joint_unreachable"].append(unreachable.mean(axis=0))
    return {k: np.stack(v) for k, v in rows.items()}, discrepancy


class Recorder:
    """Observe the vendor's original solver calls and compute support in a scratch model."""

    def __init__(self, env):
        import mujoco
        m, arm = env.model, env.arm
        self.live, self.data = m, env.data
        self.step = mujoco.mj_step
        self.model = copy.copy(m)
        self.work = mujoco.MjData(self.model)
        self.masks = (groups(m)[None] == np.arange(3)[:, None]).astype(float)
        self.gain = m.actuator_gainprm[:7, 0].copy()
        self.damping = m.actuator_biasprm[:7, 2].copy()
        self.controls = m.actuator_ctrlrange[:7].copy()
        self.limits = m.actuator_forcerange[:7].copy()
        self.names = [m.joint(int(j)).name for j in m.dof_jntid[:15]]
        require(arm.substeps == SUBSTEPS and abs(m.opt.timestep*SUBSTEPS*15-1.) < 1.e-12
                and arm.feedforward and np.array_equal(arm.act_ids, np.arange(7))
                and np.array_equal(arm.qpos_adr, np.arange(7))
                and np.array_equal(m.actuator_trnid[:7, 0], m.dof_jntid[:7])
                and np.all(m.actuator_ctrllimited[:7]) and np.all(m.actuator_forcelimited[:7])
                and np.all(m.actuator_gaintype[:7] == 0) and np.all(m.actuator_biastype[:7] == 1)
                and np.all(m.actuator_biasprm[:7, 0] == 0.)
                and np.array_equal(m.actuator_biasprm[:7, 1], -self.gain)
                and np.all(m.actuator_gear[:7, 0] == 1.) and np.all(self.damping < 0.)
                and np.array_equal(m.body_gravcomp, self.masks.sum(axis=0))
                and all(name.startswith("g/") for name in self.names[7:]) and len(set(self.names)) == 15,
                "The robot, actuator limits or gravity groups changed.")
        self.raw, self.applied, self.position, self.basis = [], [], [], []
        self.gravity_error = 0.
        self.state_digest = hashlib.sha256()

    def _components(self):
        import mujoco
        m, w = self.model, self.work
        w.qpos[:] = self.data.qpos
        mujoco.mj_kinematics(m, w)
        mujoco.mj_comPos(m, w)
        basis = []
        for mask in self.masks:
            m.body_gravcomp[:] = mask
            mujoco.mj_passive(m, w)
            basis.append(w.qfrc_gravcomp.copy())
            if not self.basis:
                torque = np.zeros(m.nv)
                for i in np.flatnonzero(mask):
                    force = -m.body_mass[i]*m.opt.gravity
                    mujoco.mj_applyFT(m, w, force, np.zeros(3), w.xipos[i], int(i), torque)
                np.testing.assert_allclose(torque, basis[-1], atol=1.e-10, rtol=0.)
        basis = np.stack(basis)
        require(not basis[:, 15:].any(), "The gravity intervention reached a task object.")
        return basis

    def __call__(self, model, data):
        require(model is self.live and data is self.data, "Unexpected simulator call during capture.")
        self.state_digest.update(data.qpos.tobytes())
        self.state_digest.update(data.qvel.tobytes())
        self.state_digest.update(data.ctrl.tobytes())
        position = data.ctrl[:7].copy()
        self.position.append(position)
        self.raw.append(self.gain*(np.clip(position, *self.controls.T)-data.qpos[:7]) + self.damping*data.qvel[:7])
        components = self._components()
        self.basis.append(components[:, :15])
        self.step(model, data)
        self.applied.append(data.actuator_force[:7].copy())
        self.gravity_error = max(self.gravity_error,
                                 float(abs(components.sum(axis=0)-data.qfrc_gravcomp).max()))

    def finish(self, steps):
        require(len(self.basis) == steps and self.gravity_error <= TOLERANCE_NM,
                "Invalid substep count or passive torque reconstruction.")
        arrays, error = moments(np.stack(self.raw), np.stack(self.applied), np.stack(self.position),
                                np.stack(self.basis), self.gain, self.limits, self.controls)
        return arrays, dict(steps=steps, state_hash=self.state_digest.hexdigest(), force_error_nm=error,
                            gravity_error_nm=self.gravity_error)


def observe(env, meta, u, q, v, strict=False):
    """Check replay drift against the archive and audit the current platform's nominal substeps."""
    import mujoco
    require(meta["role"] == "fit" and meta["method"] == "native" and meta["world"] == 0
            and len(q) == len(v) == len(u)+1 and len(u) > SWITCH and np.isfinite(u).all(),
            "Supply an ordinary fitting episode with full states.")
    obs = env.reset(meta["scene"])
    require((env.prompt, env.task.name) == (meta["prompt"], meta["task"]), "Unexpected task or prompt.")
    binary = np.empty(mujoco.mj_sizeModel(env.model), dtype=np.uint8)
    mujoco.mj_saveModel(env.model, None, binary)
    model_hash = hashlib.sha256(binary).hexdigest()
    del binary
    drift = np.empty((len(q), 2))

    def check(tick):
        require(obs.tick == tick and not env.arm.bad_rows, "Invalid task clock or command.")
        drift[tick] = abs(env.data.qpos-q[tick]).max(), abs(env.data.qvel-v[tick]).max()
        require(np.isfinite(drift[tick]).all(), "Nonfinite archived or replayed states.")
        if strict:
            replay._match_state(env, obs, tick, q, v)

    check(0)
    for t, cmd in enumerate(u[:SWITCH], 1):
        obs = env.step(cmd[:12], float(cmd[12]))
        check(t)
    capture = Recorder(env)
    with patch.object(mujoco, "mj_step", capture):
        for t, cmd in enumerate(u[SWITCH:], SWITCH+1):
            obs = env.step(cmd[:12], float(cmd[12]))
            check(t)
    result = env.summary()
    if strict:
        require(result == meta["summary"], "Original simulator summary changed.")
    arrays, report = capture.finish((len(u)-SWITCH)*SUBSTEPS)
    report.update(model_hash=model_hash, position_drift=float(drift[:, 0].max()),
                  velocity_drift=float(drift[:, 1].max()), switch_position_drift=float(drift[SWITCH, 0]),
                  exact=bool(not drift.any()), archived_success=bool(meta["summary"]["success"]),
                  local_success=bool(result["success"]), archived_hit=meta["summary"]["success_tick"],
                  local_hit=result["success_tick"])
    motor = dict(joints=capture.names, force_limits_nm=capture.limits.tolist(),
                 position_limits_rad=capture.controls.tolist(), gain=capture.gain.tolist(),
                 damping=capture.damping.tolist(), timestep_s=float(env.model.opt.timestep))
    return arrays, report, motor


def _worker(job):
    from praxis_sim.config import SimConfig, from_dict
    from praxis_sim.env import SimEnv
    cfg, runs, row, strict = job
    source = runs / "contact-scenes-v1" / row["file"]
    meta, u, _, (q, v) = replay.source_history(source)
    require(sha(source) == row["source"] and all(meta[k] == row[k] for k in ("scene", "role", "task"))
            and len(u) == row["deadline"], "The original trajectory changed.")
    c = from_dict(SimConfig, cfg)
    c.task.name = meta["task"]
    c.scene.assets_dir = os.environ["PRAXIS_SIM_CACHE"]
    spec = c.env_config()
    spec.render = False
    with SimEnv(spec) as env:
        arrays, result, motor = observe(env, meta, u, q, v, strict)
    result.update({k: row[k] for k in ("scene", "task", "role", "file", "source", "panel", "deadline")})
    return arrays, dict(result, gate_file=row["sha"]), motor


def _group(data, layouts=slice(None), settings=slice(None)):
    def take(k):
        return data[k][layouts][:, settings]

    mean_square = take("arm_mse_nm2").mean(axis=(0, 1))
    error = np.sqrt(mean_square.mean(axis=-1))
    clip = mean_square[ERRORS.index("force_clamp_only")]
    share = clip / clip.sum() if clip.sum() else np.zeros_like(clip)
    return dict(layouts=len(take("rates")), settings=take("rates").shape[1],
                arm_rms_nm=dict(zip(ERRORS, error.tolist(), strict=True)),
                arm_by_joint_rms_nm=dict(zip(ERRORS, np.sqrt(mean_square).tolist(), strict=True)),
                saturation_mse_share=share.tolist(),
                step_fraction=dict(zip(RATES, take("rates").mean((0, 1)).tolist(), strict=True)),
                joint_unreachable_fraction=take("joint_unreachable").mean((0, 1)).tolist(),
                finger_rms_nm=float(np.sqrt(take("finger_mse_nm2").mean())),
                finger_peak_nm=float(take("finger_peak_nm").max()))


def summarize(data, rows):
    n = len(rows)
    require(n > 0 and len({r["scene"] for r in rows}) == n, "Duplicate or absent layouts.")
    for name, shape in dict(arm_mse_nm2=(len(ERRORS), 7), finger_mse_nm2=(8,), finger_peak_nm=(8,),
                            rates=(len(RATES),), max_missing_nm=(7,), joint_unreachable=(7,)).items():
        x = data[name]
        require(x.shape == (n, 24, *shape) and np.isfinite(x).all() and np.all(x >= 0.),
                f"Invalid force audit field {name}.")
    require(np.all(data["rates"] <= 1.) and np.all(data["joint_unreachable"] <= 1.), "Invalid step fractions.")
    tasks = np.array([r["task"] for r in rows])
    checks = {k: max(r[k] for r in rows) for k in ("force_error_nm", "gravity_error_nm",
              "switch_position_drift", "position_drift", "velocity_drift")}
    checks.update(exact_layouts=sum(int(r["exact"]) for r in rows),
                  success_disagreements=[r["scene"] for r in rows if r["local_success"] != r["archived_success"]],
                  hit_disagreements=[r["scene"] for r in rows if r["local_hit"] != r["archived_hit"]])
    return dict(all=_group(data), by_task={str(t): _group(data, tasks == t) for t in np.unique(tasks)},
                by_severity={str(x): _group(data, settings=slice(i*8, i*8+8)) for i, x in enumerate(LEVELS)},
                by_setting=[_group(data, settings=slice(j, j+1)) for j in range(24)], checks=checks,
                nominal_steps=sum(r["steps"] for r in rows))


def verify(dest):
    info = json.loads((dest / "complete.json").read_text())
    path = dest / "moments.npz"
    require(info["format"] == FORMAT and info["gate"] == GATE and info["moments"] == sha(path)
            and info["programs"]["joint_force_audit.py"] == sha(Path(__file__)), "The audit artifact changed.")
    with np.load(path, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["scene"], [r["scene"] for r in info["rows"]])
        np.testing.assert_array_equal(z["state_hash"], [r["state_hash"] for r in info["rows"]])
        np.testing.assert_array_equal(z["settings"], machines()[1:])
        np.testing.assert_array_equal(z["errors"], ERRORS)
        np.testing.assert_array_equal(z["rate_fields"], RATES)
        require(summarize(dict(z), info["rows"]) == info["summary"], "The force summary changed.")
    return info


def run(runs, dest, settings=None, workers=4, strict=False):
    import mujoco
    import praxis_sim
    require(__debug__ and not dest.exists() and 0 < workers <= int(os.environ.get("SLURM_CPUS_PER_TASK", workers))
            and not any(os.environ.get(k) for k in ("SLURM_JOB_GPUS", "SLURM_STEP_GPUS")),
            "Supply a new output directory and adequate CPU workers with assertions enabled.")
    settings = settings or runs / "option-b-capture-v2/settings.json"
    gate, entries = _inputs(runs, settings)
    cfg = json.loads(settings.read_text())["config"]
    jobs = [(cfg, runs, r, strict) for r in entries]
    if workers == 1:
        batch = list(map(_worker, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            batch = list(pool.map(_worker, jobs))
    raw, rows, motors = zip(*batch, strict=True)
    require(all(m == motors[0] for m in motors), "The motor configuration changed across layouts.")
    data = {k: np.stack([r[k] for r in raw]) for k in raw[0]}
    summary = summarize(data, rows)
    dest.mkdir(parents=True, exist_ok=False)
    path = dest / "moments.npz"
    with path.open("xb") as f:
        np.savez_compressed(f, **data, scene=[r["scene"] for r in rows],
                            state_hash=[r["state_hash"] for r in rows], settings=machines()[1:],
                            errors=ERRORS, rate_fields=RATES)
    sim = Path(praxis_sim.__file__).parent
    info = dict(format=FORMAT, gate=GATE, gate_job=gate["job"], gate_passed=gate["gate"]["passed"],
                source=gate["source"], panel=gate["panel"], settings=sha(settings), strict=strict,
                programs={**gate["programs"], "joint_force_audit.py": sha(Path(__file__))},
                simulator={str(p.relative_to(sim)): sha(p) for p in sorted(sim.rglob("*.py"))},
                versions=dict(python=sys.version.split()[0], numpy=np.__version__, mujoco=mujoco.__version__,
                              platform=platform.system(), arch=platform.machine()),
                groups=GROUPS, settings_factors=machines()[1:].tolist(), switch=SWITCH, substeps=SUBSTEPS,
                tolerance_nm=TOLERANCE_NM, actuator=motors[0], rows=rows, moments=sha(path), summary=summary,
                notes=["The gate remains closed. This diagnostic uses the original 120 fitting layouts.",
                       "All gravity comparisons use the same nominal states from tick 21 to the recorded cutoff.",
                       "Each trace hash covers pre-step qpos, qvel and ctrl in solver order.",
                       "The model hash covers the compiled MuJoCo model after reset.",
                       "Each moment first averages substeps within layout. Layouts and gravity settings receive equal weight.",
                       "Arm RMS takes the square root after averaging squared torque errors over joints and layouts.",
                       "Each step fraction counts steps where any arm joint meets the criterion.",
                       "The minimum residual projects desired torque onto the motor force range at the same state.",
                       "Timing and saturation errors interact. Their RMS values describe separate comparisons.",
                       "The audit measures torque errors. Task outcomes require separate physical rollouts."])
    partial = dest / "complete.partial"
    with partial.open("x") as f:
        json.dump(info, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    partial.replace(dest / "complete.json")
    checked = verify(dest)
    print(json.dumps(dict(steps=summary["nominal_steps"], checks=summary["checks"], all=summary["all"])))
    print(sha(dest / "complete.json"))
    return checked


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runs", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--settings", type=Path)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--strict", action="store_true", help="Require exact archived positions, velocities and summaries.")
    run(**vars(cli.parse_args()))
