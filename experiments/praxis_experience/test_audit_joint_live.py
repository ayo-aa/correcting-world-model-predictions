"""Unit tests and a CPU integration test with synthetic policy and actual MuJoCo."""
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

import audit_joint_live as audit


def _arm():
    bias = np.zeros((8, 10))
    bias[:7, 1:3] = [-100., -10.]
    model = NS(actuator_biasprm=bias, actuator_gainprm=np.full((8, 10), 100.),
               actuator_gaintype=np.zeros(8), actuator_biastype=np.ones(8),
               actuator_ctrlrange=np.tile([-1., 1.], (8, 1)))
    return NS(model=model, data=NS(qpos=np.zeros(7), ctrl=np.zeros(8)), qpos_adr=np.arange(7),
              act_ids=np.arange(7), grip_act=7, grip_cmd=.3, feedforward=True, kv_over_kp=np.full(7, .1),
              substeps=2, q_cmd=np.zeros(7), run_substeps=None)


@pytest.mark.parametrize("activation", [21, 33])
def test_servo_clock_and_nominal_state(activation):
    arm = _arm()
    initial = arm.model.actuator_biasprm.copy()
    truth = np.tile([.01, -.4], (7,1)).T
    theta = np.tile([-.008, .5], (7,1)).T
    records = []

    def advance(model, data):
        records.append((model.actuator_biasprm[0].copy(), data.ctrl.copy()))
        data.qpos[:] = data.ctrl[:7]

    with pytest.raises(RuntimeError, match="interrupt"):
        with audit._drive(arm, truth, theta, activation, advance=advance) as trace:
            for tick in range(35):
                target = arm.q_cmd + (.2 if tick == 34 else .02)
                arm.run_substeps(arm.q_cmd, target)
                arm.q_cmd = target
            assert len(trace) == 35 and len(records) == 70
            assert records[41][0][0] == 0 and records[42][0][0] == 1
            assert records[41][0][2] == -10 and records[42][0][2] == -6
            assert all(not row[2].any() for row in trace[:activation])
            np.testing.assert_allclose(trace[activation][2], .008+.75*.02)
            np.testing.assert_allclose(trace[-1][2], .12)
            assert trace[-1][-1].all()
            np.testing.assert_allclose(records[-1][1][:7], arm.q_cmd+.12+1.5*.2)
            np.testing.assert_allclose(arm.data.ctrl[:7], arm.q_cmd+.12)
            assert records[-1][1][7] == 255*.3
            raise RuntimeError("interrupt")
    assert arm.run_substeps is None
    np.testing.assert_array_equal(arm.model.actuator_biasprm, initial)


def test_confirmation_is_relative_to_first_hit():
    stop = dict(success=True, success_tick=44, ticks=50, bad_rows=0)
    after = dict(stop, ticks=65)
    meta = dict(summary=stop, after=after, stop=50, deadline=50, hit=44, late=True,
                extension_first_hit_tick=-1, confirmed=True, continuous=False)
    d = dict(conditions=np.ones(66, bool))
    d["conditions"][[57,65]] = False
    audit._outcomes(meta, d, stop, after)
    with pytest.raises(ValueError, match="follow-up"):
        audit._outcomes(dict(meta, continuous=True), d, stop, after)
    d["conditions"][59] = False
    with pytest.raises(ValueError, match="follow-up"):
        audit._outcomes(meta, d, stop, after)
    stop.update(success=False, success_tick=None)
    after.update(success_tick=54)
    meta.update(hit=-1, late=False, confirmed=False, extension_first_hit_tick=54)
    audit._outcomes(meta, d, stop, after)
    with pytest.raises(ValueError, match="extension"):
        audit._outcomes(dict(meta, extension_first_hit_tick=-1), d, stop, after)


def test_local_window_and_estimator():
    from joint_identify import infer
    rng = np.random.default_rng(1)
    q = rng.normal(size=(13, 7))*.01
    obs = q+.005
    noisy = obs.copy()
    noisy[1:] += np.random.default_rng(12).normal(0., .001, (12,7))
    theta = infer(q, noisy)
    audit._local(theta, "local", q, obs, noisy, 12, .001, None)
    with pytest.raises(ValueError, match="local estimate"):
        audit._local(theta+.001, "local", q, obs, noisy, 12, .001, None)
    with pytest.raises(ValueError, match="sensor window"):
        audit._local(theta, "local", q, np.roll(obs, -1, axis=0), noisy, 12, .001, None)


def test_request_and_seed_integrity():
    total = 66
    proposal = np.arange(69*13).reshape(-1,13)
    request = np.vstack([proposal[:51], np.repeat(proposal[50:51], 15, axis=0)])
    d = dict(request=request, proposal=proposal, edit=np.zeros((total,7)), issued=np.zeros((total,2,7)),
             limited=np.zeros((total,7),bool), joint=np.zeros((total+1,7)), observed=np.zeros((total+1,7)),
             steps=np.array([[0,21,0,380],[21,24,1,381],[45,6,1,382]]), timing=np.zeros((3,3)),
             images=np.zeros((3,144,512,3),np.uint8), latent=np.zeros((3,1,6,40)),
             **{k:np.zeros(3) for k in ("prefix","inputs","checks")},
             **{k:np.zeros(total+1, bool) for k in ("conditions","success","done")})
    meta = dict(seed=380, stop=51, shift=21, extra=15, deadline=51, active_from=33,
                method="local", first_change=None)
    assert audit._commands(meta, d) == 33
    for key, index, message in [("issued",(44,1,6),"ramp"), ("steps",(2,3),"clock"),
                                ("edit",(32,0),"earlier"), ("request",(21,5),"proposal"),
                                ("request",(65,12),"hold")]:
        d[key][index] += 1
        with pytest.raises(ValueError, match=message):
            audit._commands(meta,d)
        d[key][index] -= 1


@pytest.mark.skipif(not os.environ.get("AUDIT_ROOT"), reason="Supply AUDIT_ROOT and offline simulator assets")
def test_mujoco_native_sampling_and_exact_replay(tmp_path, monkeypatch):
    """Use an excluded scene, synthetic tokens and synthetic frames. Load no policy weights."""
    from praxis import single_arm as arm
    from praxis_sim.config import SimConfig, from_dict
    from praxis_sim.env import SimEnv
    from joint_live import episode, schedule
    import torch
    root = Path(os.environ["AUDIT_ROOT"])
    settings = root/"runs/option-b-capture-v2/settings.json"
    assert audit.sha(settings) == audit.SETTINGS_SHA
    assert audit._release()["vendor"] == audit.RELEASE
    cfg = from_dict(SimConfig, json.loads(settings.read_text())["config"])
    cfg.task.name = "lift_cube"
    cfg.scene.download = False
    cfg.scene.assets_dir = os.environ["PRAXIS_SIM_CACHE"]
    opts = cfg.env_config()
    opts.render = opts.render_overview = False
    opts.scene.overview_width = opts.scene.overview_height = 0
    z = np.zeros(10, np.float32)
    stats = arm.NormStats(action_q01=z-.01, action_q99=z+.01, proprio_mean=z, proprio_std=z+1.)
    decode = audit._decoder(dict(embodiment="single_arm", normalization=vars(stats)))
    class Session:
        def __init__(self, seed, prompt, **kw):
            self.seed, self.prompt, self.state, self.chunk_index = seed, prompt, self, 0

        def step(self, obs):
            i = self.chunk_index
            self.chunk_index += 1
            depth = min(i,1)
            token = np.zeros((24,10), np.float32)
            token[:,[3,7]] = 1.
            token[:,0] = np.linspace(0., 1., 24)
            token = torch.from_numpy(token.reshape(1,6,40))
            anchor = arm.pose8_to_model(arm.extract_pose8(obs))
            commands = arm.actions_to_wire(token, anchor, stats, depth)
            return NS(seed=self.seed+i, depth=depth, commands=commands, pred_action_norm=token)

    rgb = np.broadcast_to(np.array([0,99,201], np.uint8), (288,512,3))
    fake = NS(renderer="synthetic", render=lambda *a, **k: dict(exterior=rgb, wrist=rgb))
    path = tmp_path/"schedule.json"
    path.write_text(json.dumps([dict(task=cfg.task.name, scene=51290, machine=22, method="local_physical")]))
    row = schedule(path)[0]
    with SimEnv(opts) as sim:
        sim.task.cfg.time_limit_s = 3.4
        with monkeypatch.context() as p:
            p.setattr(sim, "cameras", fake)
            meta, d = episode(sim, NS(session=Session), row, {}, "test", observations=True)
        assert meta["first_change"] == 33 and len(d["steps"]) == 3
        assert len(audit.replay(sim, meta, d, row, decode)) == 3
        for key, index, msg in [("qpos",(21,1),"qpos"), ("qvel",(-1,3),"qvel"),
                                ("local_input",(12,1),"sensor window"), ("joint",(22,6),"ramp"),
                                ("latent",(2,0,0,0),"token decoding"),
                                ("obs_001_1",(0,0),"policy grip")]:
            old = d[key][index]
            d[key][index] += .001
            with pytest.raises(ValueError, match=msg):
                audit.replay(sim, meta, d, row, decode)
            d[key][index] = old

    # Exercise the public command with real archive layouts and a shortened,
    # isolated test deadline. The production settings hash remains immutable.
    from contextlib import nullcontext
    from tempfile import TemporaryDirectory
    import placement_loop
    import joint_live
    with TemporaryDirectory(dir=tmp_path) as tmp:
        root = Path(tmp)
        short = root/"runs/option-b-capture-v2/settings.json"
        short.parent.mkdir(parents=True)
        data = json.loads(settings.read_text())
        data["config"]["task"]["time_limit_s"] = 3.4
        short.write_text(json.dumps(data))
        model = root/"models/praxis-1-droid/config.json"
        model.parent.mkdir(parents=True)
        model.write_text(json.dumps(dict(embodiment="single_arm", normalization={
            k: v.tolist() for k,v in vars(stats).items()})))
        for module in [audit, joint_live]:
            monkeypatch.setattr(module, "SETTINGS_SHA", audit.sha(short))
        monkeypatch.delenv("SLURM_JOB_END_TIME", raising=False)
        pipe = NS(session=Session)
        fake.close = lambda: None
        def environment(*args, **kwargs):
            sim = SimEnv(opts)
            sim.task.cfg.time_limit_s = 3.4
            sim.cameras = fake
            return sim
        monkeypatch.setattr(placement_loop, "environment", environment)
        monkeypatch.setattr(joint_live, "_runtime", lambda *args:
                            nullcontext(("CPU", lambda _: (pipe, data["config"]), None)))
        case = root/"runs/synthetic"
        joint_live.run(root, path, case, observations=True)
        result = audit.run(root, path, case, root/"verified", workers=1)
        assert result["ticks"] == 66 and result["states"] == 67 and result["calls"] == 3
        assert json.loads((root/"verified/complete.json").read_text()) == result
        with pytest.raises(ValueError, match="new audit"):
            audit.run(root, path, case, root/"verified")
        (case/row["file"]).write_bytes(b"changed")
        with pytest.raises(ValueError, match="Changed archive"):
            audit.run(root, path, case, root/"other", workers=1)
        assert not (root/"other").exists()
