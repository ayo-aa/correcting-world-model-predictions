"""Analytical and optional training-side MuJoCo checks for the servo gate."""
from copy import deepcopy
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

import servo_probe as p


SERVO = p.Servo(.3137255, 100., 10.)


@pytest.mark.parametrize("plant", p.PLANTS)
def test_force_inverse_matches_instantaneous_nominal_force_without_regularization(monkeypatch, plant):
    monkeypatch.setattr(p, "REGULARIZER", 0.)
    sent, raw = p.correction(.55, .5, .4, .025, SERVO, plant, "force_inverse")
    assert 0. < raw < 1. and sent == raw
    assert SERVO.force(sent, .4, .025, plant) == pytest.approx(SERVO.force(.55, .4, .025), abs=1.e-12)


def test_regularized_inverse_solves_the_scalar_tracking_objective():
    plant = (.5, 2.)
    _, raw = p.correction(.55, .5, .4, .025, SERVO, plant, "force_inverse")
    delta = SERVO.force(raw, .4, .025, plant)-SERVO.force(.55, .4, .025)
    scale = plant[0]*SERVO.gain*SERVO.control_max
    gradient = delta/scale+p.REGULARIZER*(raw-.55)
    assert gradient == pytest.approx(0., abs=1.e-14)


@pytest.mark.parametrize("method", ["original", "stiffness_inverse", "force_inverse"])
def test_nominal_inverse_preserves_original_commands_bit_for_bit(method):
    rng = np.random.default_rng(42)
    for value in rng.uniform(size=100).astype(np.float32).astype(float):
        assert p.correction(value, .2, .17, -.01, SERVO, (1., 1.), method) == (value, value)


@pytest.mark.parametrize("method", ["original", "gap_feedback"])
def test_simple_controls_ignore_privileged_state(method):
    a = p.correction(.6, .4, 0., 0., SERVO, (.5, 2.), method)
    b = p.correction(.6, .4, .8, 9., SERVO, (2., .5), method)
    assert a == b


@pytest.mark.parametrize("command,length,endpoint", [(1., 0., 1.), (0., .8, 0.)])
def test_unreachable_inverse_commands_are_clipped_and_exposed(command, length, endpoint):
    sent, raw = p.correction(command, .2, length, 0., SERVO, (.5, 1.), "force_inverse")
    assert sent == endpoint and (raw < 0. or raw > 1.)


def test_stiffness_control_matches_full_inverse_when_damping_is_unchanged():
    args = (.7, .4, .4, .05, SERVO, (2., 1.))
    assert p.correction(*args, "stiffness_inverse") == p.correction(*args, "force_inverse")


@pytest.mark.parametrize("plant", p.PLANTS)
def test_servo_changes_preserve_equilibrium_and_other_actuators(plant):
    gain = np.zeros((3, 10)); gain[:, 0] = [7., SERVO.gain, 9.]
    bias = np.zeros((3, 10)); bias[:, 1] = [-8., -100., -10.]; bias[:, 2] = [-2., -10., -3.]
    model = NS(actuator_gainprm=gain.copy(), actuator_biasprm=bias.copy())
    p.install(model, 1, gain, bias, plant)
    np.testing.assert_array_equal(model.actuator_gainprm[[0, 2]], gain[[0, 2]])
    np.testing.assert_array_equal(model.actuator_biasprm[[0, 2]], bias[[0, 2]])
    assert model.actuator_gainprm[1, 0] == gain[1, 0]*plant[0]
    assert model.actuator_biasprm[1, 1] == -100.*plant[0]
    assert model.actuator_biasprm[1, 2] == -10.*plant[1]


def test_tendon_encoders_ignore_stale_derived_state():
    sensor = p.Tendon(np.array([1, 3]), np.array([0, 2]), np.array([.5, .5]))
    data = NS(qpos=np.array([0., .3, 0., .5]), qvel=np.array([.02, 0., -.01]),
              actuator_length=np.array([999.]), actuator_velocity=np.array([999.]))
    assert sensor.read(data) == pytest.approx((.4, .005))


def test_retention_tail_has_no_effect_on_primary_success():
    conditions = np.zeros(116, bool)
    conditions[100:116] = True
    at_cutoff = p.outcome(100, 100, conditions)
    assert at_cutoff["success"] and at_cutoff["retained"] and at_cutoff["continuous_retention"]
    after_cutoff = p.outcome(101, 100, conditions)
    assert not after_cutoff["success"] and after_cutoff["tail_success"] and not after_cutoff["retained"]
    missing = p.outcome(None, 100, conditions)
    assert not missing["success"] and not missing["retained"] and missing["hit"] == -1


@pytest.mark.parametrize("command", [-.01, 1.01, float("nan")])
def test_invalid_archived_commands_fail_closed(command):
    with pytest.raises(ValueError):
        p.correction(command, .5, .4, 0., SERVO, (1., 1.), "original")


def test_allocation_is_restricted_to_136_fitting_and_selection_layouts(monkeypatch):
    called = []
    def allocation(runs, roles, part, total):
        called.append((roles, part, total))
        return [], dict(assigned_count=136, source="source", panels={"contact-fit-v1": "panel"})
    monkeypatch.setattr(p.opening, "jobs", allocation)
    rows, protocol = p.allocation(Path("/virtual/runs"), part=2, total=4)
    assert called == [(("fit", "select"), 2, 4)]
    assert protocol["preview_ticks"] == protocol["arm_delay"] == 0
    assert protocol["privileged_methods"] == ["stiffness_inverse", "force_inverse"]
    assert rows == [] and protocol["assigned_count"] == 136


def test_real_cpu_tendon_gate_with_locally_replayed_training_reference(monkeypatch):
    """Optional CPU integration test; uses one fitting layout and creates no files."""
    needed = ("SERVO_PROBE_RUNS", "SERVO_PROBE_SETTINGS", "PRAXIS_SIM_CACHE")
    if not all(os.environ.get(k) for k in needed):
        pytest.skip("Local simulator inputs are optional")
    import mujoco
    from praxis_sim.config import SimConfig, from_dict
    from praxis_sim.env import SimEnv
    runs = Path(os.environ["SERVO_PROBE_RUNS"])
    source = runs/"contact-scenes-v1/fit-41000-lift_cube.npz"
    panel = runs/"contact-fit-v1"/source.name
    meta, u, _, _, z = p.replay._inputs(source, panel)
    meta, z = deepcopy(meta), deepcopy(z)
    cfg = from_dict(SimConfig, json.loads(Path(os.environ["SERVO_PROBE_SETTINGS"]).read_text())["config"])
    cfg.task.name = "lift_cube"
    cfg.scene.assets_dir = os.environ["PRAXIS_SIM_CACHE"]
    spec = cfg.env_config(); spec.render = False
    with SimEnv(spec) as env:
        obs = env.reset(meta["scene"])
        servo, tendon = p.identify(env)
        # A forward pass validates the fixed-tendon encoder formula separately.
        mujoco.mj_forward(env.model, env.data)
        length, velocity = tendon.read(env.data)
        np.testing.assert_allclose([length, velocity],
            [env.data.actuator_length[env.arm.grip_act], env.data.actuator_velocity[env.arm.grip_act]], atol=1.e-14)
        obs = env.reset(meta["scene"])
        names = p.replay.names_for(env)
        bodies = [env.model.body(n).id for n in names]
        geometry = {env.model.geom(n).id: i for i, n in enumerate(names)}
        pads = {int(g): 1 if "left" in n else 2 for g, n in env.task._pad_ids.items()}
        q, v, hand, obj, touch, success = [], [], [], [], [], []
        for tick in range(len(u)+1):
            q.append(env.data.qpos.copy()); v.append(env.data.qvel.copy())
            h, x = p.replay.sensors(env, obs, bodies)
            hand.append(h); obj.append(x); touch.append(p.replay.contacts(env, pads, geometry)[0])
            success.append(bool(obs.status.success))
            if tick < len(u):
                obs = env.step(u[tick, :12], float(u[tick, 12]))
        q, v, hand, obj, touch, success = map(np.asarray, (q, v, hand, obj, touch, success))
        meta["summary"] = env.summary()
        before = z["tick"][:, None]+np.arange(-6, 1)
        after = z["tick"][:, None]+np.arange(1, 13)
        for key, value in (("prior_hand", hand[before]), ("prior_obj", obj[before]),
                           ("touch0", touch[z["tick"]]), ("already", success[z["tick"]])):
            z[key][:] = value
        for key, value in (("hand", hand[after]), ("obj", obj[after]), ("touch", touch[after])):
            z[key][:, 0, 0] = value
        z["flags"][:, 0, 0, 0] = success[z["tick"]+12]
        monkeypatch.setattr(p.replay, "_inputs", lambda *args: (meta, u, q, v, z))
        original_gain, original_bias = env.model.actuator_gainprm.copy(), env.model.actuator_biasprm.copy()
        info, data = p.evaluate(env, source, panel)
        assert info["verified"] and data["success"].shape == (7, 4)
        assert data["hand"].shape[:3] == (7, 4, len(u)-21+15+1)
        np.testing.assert_array_equal(env.model.actuator_gainprm, original_gain)
        np.testing.assert_array_equal(env.model.actuator_biasprm, original_bias)
        np.testing.assert_array_equal(data["hand"][0, 0], data["hand"][0, 2])
        np.testing.assert_array_equal(data["hand"][0, 0], data["hand"][0, 3])
