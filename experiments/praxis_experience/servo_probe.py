"""CPU recovery gate for changes to the physical 2F-85 tendon servo.

The informed inverses use current tendon encoders as privileged diagnostics.
All controllers execute the archived wrist request and read no future commands.
Primary success uses the archive cutoff; a common final-command hold supplies
fifteen additional ticks for retention checks. Every assigned layout remains.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

import opening_probe as opening
import timing_replay as replay
from grip_replay import initial_state

SWITCH, FOLLOWUP = 21, 15
PLANTS = ((1., 1.), (.5, 1.), (2., 1.), (1., .5), (1., 2.), (.5, .5), (2., 2.))
METHODS = ("original", "gap_feedback", "stiffness_inverse", "force_inverse")
REGULARIZER, FEEDBACK_GAIN = .01, .5


@dataclass(frozen=True)
class Servo:
    gain: float
    stiffness: float
    damping: float
    control_max: float = 255.

    def force(self, command, length, velocity, plant=(1., 1.)):
        s, r = plant
        return s*self.gain*self.control_max*command-s*self.stiffness*length-r*self.damping*velocity


def correction(command, measured_gap, length, velocity, servo, plant, method):
    """Return bounded and unbounded commands; measured_gap is normalized closure.

    The inverse minimizes normalized instantaneous force error squared plus
    REGULARIZER times command deviation squared. Each request then holds for
    one control tick. Saturated commands retain their unconstrained value.
    """
    s, r = plant
    if (method not in METHODS or not np.isfinite([command, measured_gap, length, velocity, s, r]).all()
            or not 0. <= command <= 1. or not 0. <= measured_gap <= 1. or min(s, r) <= 0.):
        raise ValueError("Use finite current measurements, a valid command and positive servo scales")
    if method == "original":
        raw = command
    elif method == "gap_feedback":
        raw = command+FEEDBACK_GAIN*(command-measured_gap)
    else:
        assumed_damping = r if method == "force_inverse" else 1.
        if (s, assumed_damping) == (1., 1.):
            raw = command
        else:
            inverse = (command/s + ((s-1.)*servo.stiffness*length
                       +(assumed_damping-1.)*servo.damping*velocity)/(s*servo.gain*servo.control_max))
            raw = (inverse+REGULARIZER*command)/(1.+REGULARIZER)
    return float(np.clip(raw, 0., 1.)), float(raw)


@dataclass(frozen=True)
class Tendon:
    qpos: np.ndarray
    qvel: np.ndarray
    coefficients: np.ndarray

    def read(self, data):
        # Direct encoder coordinates remain valid immediately after a reset.
        # MuJoCo derived actuator_length/velocity can still describe a later state.
        return (float(self.coefficients @ data.qpos[self.qpos]),
                float(self.coefficients @ data.qvel[self.qvel]))


def identify(env):
    import mujoco
    m, a = env.model, env.arm.grip_act
    assert m.actuator_gaintype[a] == mujoco.mjtGain.mjGAIN_FIXED
    assert m.actuator_biastype[a] == mujoco.mjtBias.mjBIAS_AFFINE
    assert m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_TENDON
    np.testing.assert_array_equal(m.actuator_ctrlrange[a], [0., 255.])
    np.testing.assert_array_equal(m.actuator_forcerange[a], [-5., 5.])
    assert m.actuator_ctrllimited[a] and m.actuator_forcelimited[a]
    assert m.actuator_biasprm[a, 0] == 0. and np.all(m.actuator_gainprm[a, 1:] == 0.)
    assert np.all(m.actuator_biasprm[a, 3:] == 0.)
    servo = Servo(float(m.actuator_gainprm[a, 0]), -float(m.actuator_biasprm[a, 1]),
                  -float(m.actuator_biasprm[a, 2]))
    assert min(servo.gain, servo.stiffness, servo.damping) > 0.
    t = int(m.actuator_trnid[a, 0])
    ix = np.arange(m.tendon_adr[t], m.tendon_adr[t]+m.tendon_num[t])
    assert len(ix) == 2 and np.all(m.wrap_type[ix] == mujoco.mjtWrap.mjWRAP_JOINT)
    joints = m.wrap_objid[ix]
    assert np.all(m.jnt_type[joints] == mujoco.mjtJoint.mjJNT_HINGE)
    coefficients = m.wrap_prm[ix]*m.actuator_gear[a, 0]
    np.testing.assert_array_equal(coefficients, [.5, .5])
    return servo, Tendon(m.jnt_qposadr[joints].copy(), m.jnt_dofadr[joints].copy(), coefficients.copy())


def install(model, actuator, gain, bias, plant):
    s, r = plant
    model.actuator_gainprm[:] = gain
    model.actuator_biasprm[:] = bias
    model.actuator_gainprm[actuator, 0] *= s
    model.actuator_biasprm[actuator, 1] *= s
    model.actuator_biasprm[actuator, 2] *= r
    # The isolated actuator equilibrium G*255*u/K remains unchanged.
    np.testing.assert_allclose(model.actuator_gainprm[actuator, 0]/-model.actuator_biasprm[actuator, 1],
                               gain[actuator, 0]/-bias[actuator, 1], rtol=0., atol=1.e-15)


def outcome(hit, cutoff, conditions):
    primary = hit is not None and hit <= cutoff
    assert len(conditions) == cutoff+FOLLOWUP+1
    return dict(success=bool(primary), hit=-1 if hit is None else int(hit),
                retained=bool(primary and conditions[hit+FOLLOWUP]),
                continuous_retention=bool(primary and conditions[hit:hit+FOLLOWUP+1].all()),
                tail_success=bool(hit is not None and hit > cutoff), final_condition=bool(conditions[-1]))


def branch(env, base, plant, method, servo, tendon):
    replay.reset_branch(env, base["snapshot"])
    np.testing.assert_array_equal(initial_state(env), base["snapshot"][0][0])
    np.testing.assert_array_equal(env.data.qpos, base["q"][SWITCH])
    np.testing.assert_array_equal(env.data.qvel, base["v"][SWITCH])
    original, cutoff = base["u"], len(base["u"])
    command = np.vstack((original[SWITCH:], np.repeat(original[-1:], FOLLOWUP, axis=0)))
    conditions = np.r_[base["conditions"][:SWITCH+1], np.zeros(len(command), bool)]
    fields = {k: [] for k in ("hand", "obj", "touch", "issued_grip", "unbounded_grip",
                               "diagnostic_length", "diagnostic_velocity", "nominal_force_raw",
                               "altered_force_raw", "force_sample", "command_saturated")}
    fields["hand"].append(base["ref"][0][SWITCH])
    fields["obj"].append(base["ref"][1][SWITCH])
    fields["touch"].append(base["ref"][2][SWITCH])
    q, v = [env.data.qpos.copy()], [env.data.qvel.copy()]
    observed_gap = float(base["ref"][0][SWITCH, 3])
    hit = env.task.status.success_tick
    checks = 0
    parity = plant == (1., 1.) and method != "gap_feedback"
    for i, row in enumerate(command):
        tick = SWITCH+i+1
        length, velocity = tendon.read(env.data)
        sent, raw = correction(float(row[12]), observed_gap, length, velocity, servo, plant, method)
        fields["issued_grip"].append(sent); fields["unbounded_grip"].append(raw)
        fields["diagnostic_length"].append(length); fields["diagnostic_velocity"].append(velocity)
        fields["nominal_force_raw"].append(servo.force(row[12], length, velocity))
        fields["altered_force_raw"].append(servo.force(sent, length, velocity, plant))
        fields["command_saturated"].append(bool(raw < 0. or raw > 1.))
        obs = env.step(row[:12], sent)
        assert obs.tick == tick
        observed_gap = float(obs.grip)
        h, x = replay.sensors(env, obs, base["bodies"])
        touch, count = replay.contacts(env, base["pads"], base["geometry"])
        checks += count
        fields["hand"].append(h); fields["obj"].append(x); fields["touch"].append(touch)
        fields["force_sample"].append(float(env.data.actuator_force[env.arm.grip_act]))
        q.append(env.data.qpos.copy()); v.append(env.data.qvel.copy())
        conditions[tick] = bool(env.task.condition(env.data, obs.grip))
        if hit is None and obs.status.success:
            hit = tick
        if parity and tick <= cutoff:
            replay._match_state(env, obs, tick, base["q"], base["v"])
            for actual, expected in ((h, base["ref"][0][tick]), (x, base["ref"][1][tick]),
                                     (touch, base["ref"][2][tick])):
                np.testing.assert_array_equal(actual, expected)
            if tick == cutoff:
                assert env.summary() == base["meta"]["summary"]
    assert env.arm.bad_rows == base["snapshot"][0][4]
    values = {k: np.asarray(v) for k, v in fields.items()}
    values.update(qpos=np.asarray(q), qvel=np.asarray(v), conditions=conditions,
                  **{k: np.asarray(v) for k, v in outcome(hit, cutoff, conditions).items()})
    active = cutoff-SWITCH
    values.update(width_error_mm=np.asarray(85*np.abs(values["hand"][1:active+1, 3]-base["ref"][0][SWITCH+1:, 3]).mean()),
                  pinch_error_mm=np.asarray(1000*np.linalg.norm(values["hand"][1:active+1, 4:7]-base["ref"][0][SWITCH+1:, 4:7], axis=-1).mean()),
                  object_error_mm=np.asarray(1000*np.linalg.norm(values["obj"][1:active+1]-base["ref"][1][SWITCH+1:], axis=-1).mean()),
                  command_saturation_rate=np.asarray(values["command_saturated"][:active].mean()),
                  force_limit_sample_rate=np.asarray((np.abs(values["force_sample"][:active]) >= 5.-1.e-9).mean()),
                  force_match_error=np.asarray(np.abs(np.clip(values["altered_force_raw"][:active], -5., 5.)
                                                     -np.clip(values["nominal_force_raw"][:active], -5., 5.)).mean()),
                  ik_misses=np.asarray(env.arm.ik_misses-base["snapshot"][0][3]), checked=np.asarray(checks))
    assert all(np.isfinite(a).all() for a in values.values() if a.dtype.kind == "f")
    return values


def evaluate(env, source, panel):
    meta, u, q, v, z = replay._inputs(source, panel)
    assert meta["role"] in ("fit", "select") and len(u) > SWITCH
    assert np.isfinite(u).all() and np.all((u[:, 12] >= 0.) & (u[:, 12] <= 1.))
    u = np.asarray(u, dtype=np.float64)
    obs = env.reset(meta["scene"])
    assert env.task.name == meta["task"] and env.prompt == meta["prompt"]
    servo, tendon = identify(env)
    names = replay.names_for(env)
    bodies = [env.model.body(n).id for n in names]
    geometry = {env.model.geom(n).id: i for i, n in enumerate(names)}
    pads = {int(g): 1 if "left" in n else 2 for g, n in env.task._pad_ids.items()}
    conditions = [bool(env.task.condition(env.data, obs.grip))]
    step = env.step
    def tracked(pose, grip):
        observed = step(pose, grip)
        conditions.append(bool(env.task.condition(env.data, observed.grip)))
        return observed
    with patch.object(env, "step", tracked):
        snapshot, ref = replay._reference(env, meta, u, q, v, z, SWITCH, obs, pads, geometry, bodies)
    invariant_names = ("body_mass", "body_inertia", "dof_damping", "geom_friction",
                       "actuator_ctrlrange", "actuator_forcerange", "actuator_gear", "actuator_trnid")
    invariant = {k: np.asarray(getattr(env.model, k)).copy() for k in invariant_names}
    gain, bias = env.model.actuator_gainprm.copy(), env.model.actuator_biasprm.copy()
    base = dict(u=u, q=q, v=v, meta=meta, snapshot=snapshot, ref=ref, conditions=np.asarray(conditions),
                bodies=bodies, geometry=geometry, pads=pads)
    cells = []
    try:
        for plant in PLANTS:
            install(env.model, env.arm.grip_act, gain, bias, plant)
            for method in METHODS:
                for key, value in invariant.items():
                    np.testing.assert_array_equal(getattr(env.model, key), value)
                cells.append(branch(env, base, plant, method, servo, tendon))
        install(env.model, env.arm.grip_act, gain, bias, (1., 1.))
        repeated = branch(env, base, (1., 1.), "original", servo, tendon)
        for key, value in repeated.items():
            np.testing.assert_array_equal(cells[0][key], value)
    finally:
        env.model.actuator_gainprm[:] = gain
        env.model.actuator_biasprm[:] = bias
    for key, value in invariant.items():
        np.testing.assert_array_equal(getattr(env.model, key), value)
    shape = (len(PLANTS), len(METHODS))
    data = {k: np.stack([c[k] for c in cells]).reshape(*shape, *cells[0][k].shape) for k in cells[0]}
    data.update(original=u, initial_state=snapshot[0][0], original_gain=gain, original_bias=bias,
                model_body_mass=invariant["body_mass"], model_body_inertia=invariant["body_inertia"],
                qpos_indices=tendon.qpos, qvel_indices=tendon.qvel, tendon_coefficients=tendon.coefficients)
    info = dict(role=meta["role"], task=meta["task"], scene=meta["scene"], prompt=meta["prompt"],
                source=opening.sha(source), panel=opening.sha(panel), verified=True, cutoff=len(u),
                objects=names, switch=SWITCH, followup=FOLLOWUP, servo=servo.__dict__,
                start_sha=opening.array_hash(snapshot[0][0]),
                invariant_sha={k: opening.array_hash(v) for k, v in invariant.items()},
                privileged_methods=["stiffness_inverse", "force_inverse"],
                privileged_fields=["diagnostic_length", "diagnostic_velocity"])
    validate(info, data)
    return info, data


def validate(meta, data):
    n = len(data["original"])-SWITCH+FOLLOWUP
    shape = (len(PLANTS), len(METHODS))
    assert meta["verified"] and meta["role"] in ("fit", "select") and meta["cutoff"] == len(data["original"])
    assert meta["start_sha"] == opening.array_hash(data["initial_state"])
    for key in ("hand", "obj", "touch", "qpos", "qvel"):
        assert data[key].shape[:3] == (*shape, n+1)
    for key in ("issued_grip", "unbounded_grip", "diagnostic_length", "diagnostic_velocity",
                "nominal_force_raw", "altered_force_raw", "force_sample", "command_saturated"):
        assert data[key].shape == (*shape, n)
    assert data["conditions"].shape == (*shape, meta["cutoff"]+FOLLOWUP+1)
    assert np.all((data["issued_grip"] >= 0.) & (data["issued_grip"] <= 1.))
    for value in data.values():
        if value.dtype.kind == "f":
            assert np.isfinite(value).all()
    for key in ("qpos", "qvel"):
        initial = data[key][:, :, 0]
        np.testing.assert_array_equal(initial, np.broadcast_to(initial[0, 0], initial.shape))
    original = np.r_[data["original"][SWITCH:, 12], np.repeat(data["original"][-1, 12], FOLLOWUP)]
    np.testing.assert_array_equal(data["issued_grip"][:, 0], np.broadcast_to(original, (len(PLANTS), n)))
    for index in (0, 2, 3):
        np.testing.assert_array_equal(data["issued_grip"][0, index], original)
    np.testing.assert_array_equal(data["issued_grip"], np.clip(data["unbounded_grip"], 0., 1.))
    np.testing.assert_array_equal(data["command_saturated"],
        (data["unbounded_grip"] < 0.) | (data["unbounded_grip"] > 1.))
    servo = Servo(**meta["servo"])
    for i, plant in enumerate(PLANTS):
        for j, method in enumerate(METHODS):
            length = data["diagnostic_length"][i, j]
            velocity = data["diagnostic_velocity"][i, j]
            np.testing.assert_allclose(length, data["qpos"][i, j, :-1, data["qpos_indices"]].T
                                       @ data["tendon_coefficients"], rtol=0., atol=1.e-14)
            np.testing.assert_allclose(velocity, data["qvel"][i, j, :-1, data["qvel_indices"]].T
                                       @ data["tendon_coefficients"], rtol=0., atol=1.e-14)
            for key, expected in (("nominal_force_raw", servo.force(original, length, velocity)),
                    ("altered_force_raw", servo.force(data["issued_grip"][i, j], length, velocity, plant))):
                np.testing.assert_allclose(data[key][i, j], expected, rtol=0., atol=1.e-12)
            hit = int(data["hit"][i, j])
            assert hit == -1 or 0 <= hit <= meta["cutoff"]+FOLLOWUP
            expected = outcome(None if hit == -1 else hit, meta["cutoff"], data["conditions"][i, j])
            for key, value in expected.items():
                assert data[key][i, j] == value


def allocation(runs, part=0, total=1):
    assigned, source = opening.jobs(runs, ("fit", "select"), part, total)
    assert source["assigned_count"] == 136
    version = opening.versions()
    version.update({k: opening.sha(Path(__file__).with_name(k)) for k in ("servo_probe.py", "timing_replay.py")})
    protocol = dict(format="physical-tendon-servo-gate-v1", source=source["source"], panels=source["panels"],
        settings=opening.SETTINGS_SHA, roles=["fit", "select"], part=part, total=total, assigned_count=136,
        plants=[list(v) for v in PLANTS], plant_fields=["gain_and_stiffness_scale", "damping_scale"],
        methods=list(METHODS), regularizer=REGULARIZER, feedback_gain=FEEDBACK_GAIN,
        switch=SWITCH, followup=FOLLOWUP, preview_ticks=0, arm_delay=0, version=version,
        primary="Success by original archive cutoff", retention="Common final-command hold for fifteen extra ticks",
        measurement="hand[3] is normalized closure; width_error_mm is 85 times closure deviation from the nominal replay",
        force_units="MuJoCo fixed-tendon generalized effort; force-limit statistics sample once per control tick",
        privileged_methods=["stiffness_inverse", "force_inverse"],
        diagnostic="Informed 15 Hz force matching uses current tendon encoders; commands hold across physics substeps",
        saturation="Command clipping and force-limit samples are separate; force samples are taken at 15 Hz")
    return assigned, protocol


def record(path, entry, protocol):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["metadata"]))
        data = {k: z[k] for k in z.files if k != "metadata"}
    validate(meta, data)
    assert meta["protocol"] == protocol
    assert (meta["role"], meta["task"], meta["scene"], meta["source"], meta["panel"]) == (
        entry["role"], entry["task"], entry["scene"], entry["sha"], entry["panel_sha"])
    summary = {k: data[k].tolist() for k in ("success", "retained", "continuous_retention", "tail_success",
                "width_error_mm", "pinch_error_mm", "object_error_mm", "command_saturation_rate",
                "force_limit_sample_rate", "force_match_error", "hit", "final_condition", "ik_misses")}
    return dict(file=path.name, sha=opening.sha(path), role=meta["role"], scene=meta["scene"], task=meta["task"],
                cutoff=meta["cutoff"], branches=len(PLANTS)*len(METHODS), summary=summary)


def worker(job):
    from praxis_sim.config import SimConfig, from_dict
    from praxis_sim.env import SimEnv
    cfg, runs, dest, entry, protocol = job
    config = from_dict(SimConfig, cfg)
    config.task.name = entry["task"]
    config.scene.assets_dir = os.environ["PRAXIS_SIM_CACHE"]
    spec = config.env_config(); spec.render = False
    start = time.monotonic()
    with SimEnv(spec) as env:
        meta, data = evaluate(env, runs/"contact-scenes-v1"/entry["file"], runs/entry["panel"]/entry["file"])
    meta["protocol"] = protocol
    path = dest/entry["file"]
    opening.save_rollout(path, meta, data)
    row = record(path, entry, protocol)
    print("Completed", entry["scene"], entry["task"], round(time.monotonic()-start, 2), flush=True)
    return row


def run(settings, runs, dest, workers=16, part=0, total=1):
    if not __debug__:
        raise RuntimeError("Exact replay checks require Python assertions")
    assert not os.environ.get("SLURM_JOB_GPUS") and opening.sha(settings) == opening.SETTINGS_SHA
    assert 0 < workers <= int(os.environ.get("SLURM_CPUS_PER_TASK", workers))
    entries, protocol = allocation(runs, part, total)
    config = json.loads(settings.read_text())["config"]
    with opening.output_lock(dest):
        planned = dict(protocol=protocol, assigned=entries)
        if (dest/"plan.json").exists():
            assert json.loads((dest/"plan.json").read_text()) == planned
        else:
            opening.write_json(dest/"plan.json", planned)
        pending = []
        for entry in entries:
            if (dest/entry["file"]).exists():
                record(dest/entry["file"], entry, protocol)
            else:
                pending.append((config, runs, dest, entry, protocol))
        if workers == 1:
            for job in pending:
                worker(job)
        elif pending:
            with ProcessPoolExecutor(max_workers=min(workers, len(pending))) as pool:
                for _ in pool.map(worker, pending):
                    pass
        rows = [record(dest/e["file"], e, protocol) for e in entries]
        result = dict(protocol=protocol, rows=rows, verified=True, layouts=len(rows),
                      branches=sum(r["branches"] for r in rows), job=os.environ.get("SLURM_JOB_ID"))
        if (dest/"complete.json").exists():
            old = json.loads((dest/"complete.json").read_text())
            assert {k: v for k, v in old.items() if k != "job"} == {k: v for k, v in result.items() if k != "job"}
        else:
            opening.write_json(dest/"complete.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("settings", "runs", "dest"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--total", type=int, default=1)
    run(**vars(parser.parse_args()))
