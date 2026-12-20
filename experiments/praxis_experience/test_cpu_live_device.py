"""CPU-only integration checks with a tiny policy and deterministic simulator."""
import json
import os
import sys
from contextlib import contextmanager
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

import closed_loop
import cpu_live_device as live
import placement_loop
import praxis_device


class Rig:
    prompt = "Lift the cube."
    cameras = NS(renderer="llvmpipe mock")

    def __init__(self):
        self.task = NS(name="lift_cube", cfg=NS(time_limit_s=11.), hold_ticks=4,
                       _pad_ids={1: "left", 2: "right"}, condition=lambda *args: False,
                       objects=lambda: [NS(name="red_cube")])
        self.model = NS(geom_friction=np.ones((3, 3)), geom_size=np.ones((3, 3)),
                        body=lambda k: NS(id=0), geom=lambda k: NS(id=0))
        self.arm = NS(pinch=lambda: np.zeros(3))

    @property
    def max_ticks(self):
        return round(self.task.cfg.time_limit_s*15)

    def obs(self):
        frame = np.broadcast_to(np.array([0, self.tick, 255], np.uint8), (288, 512, 3))
        return NS(tick=self.tick, grip=self.data.qpos[0], ee_pose=np.zeros(7),
                  status=NS(success=False), exterior=frame, wrist=frame)

    def reset(self, scene):
        assert scene == 51290
        self.tick = 0
        self.data = NS(qpos=np.zeros(1), qvel=np.zeros(1), xpos=np.zeros((1, 3)), contact=[])
        return self.obs()

    def step(self, arm, grip):
        self.tick += 1
        self.data.qvel[:] = grip-self.data.qpos
        self.data.qpos[:] = grip
        return self.obs()

    def summary(self):
        return dict(success_tick=None, success=False, ticks=self.tick, bad_rows=0)


class History:
    """Only a history-aware collector sees the finger edit after the stream resets."""
    frozen = False

    def __init__(self):
        self.grips = []

    def push(self, obs):
        self.latest = obs
        self.grips.append(0 if self.frozen else obs.grip)

    def obs_dict(self):
        return {"tick": self.latest.tick, "grip": np.asarray(self.grips, dtype=np.float32)}


class Check:
    bad_ticks = 0

    def __call__(self, obs):
        assert obs.exterior.dtype == np.uint8


class Session:
    def __init__(self, calls, prompt, seed, **options):
        self.calls, self.prompt, self.seed = calls, prompt, seed
        self.state = self
        self.chunk_index = 0

    def prepare(self, obs, _):
        assert obs["tick"] == (0, 21, 45)[self.chunk_index]
        return NS(prompt=self.prompt, chunk_index=self.chunk_index, depth=min(1, self.chunk_index))

    def finish(self, x, latent):
        self.chunk_index += 1
        length = 24 if x.depth else 21
        return np.full((length, 12), float(latent[0])), np.zeros(length)

    def step(self, obs):
        x = self.prepare(obs, None)
        seed = self.seed + self.chunk_index
        self.calls.append((seed, obs["tick"]))
        latent = torch.tensor([obs["grip"].sum()])
        return NS(seed=seed, depth=x.depth, commands=self.finish(x, latent), pred_action_norm=latent)


@pytest.fixture
def runtime(monkeypatch, tmp_path):
    calls, events = [], []
    env = Rig()
    single = NS(TILE_U8_PINNED=True, text_encoder_prompt=lambda x: x, wire_to_arrays=lambda x: x)
    gl = NS(prepare=lambda **kw: pytest.fail("GPU renderer"))
    monkeypatch.setitem(sys.modules, "praxis", NS(single_arm=single))
    monkeypatch.setitem(sys.modules, "praxis_sim", NS(gl=gl))
    monkeypatch.setitem(sys.modules, "praxis_sim.scene", NS(CONTROL_HZ=15))
    monkeypatch.setitem(sys.modules, "praxis.sim.loop", NS(History=History, FrameCheck=Check))
    monkeypatch.setattr(placement_loop, "initial_hash", lambda sim: "init")
    monkeypatch.setattr(closed_loop, "initial_hash", lambda sim: "init")
    monkeypatch.setenv("SLURM_JOB_ID", "923")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "40")
    monkeypatch.delenv("SLURM_JOB_GPUS", raising=False)
    monkeypatch.delenv("SLURM_STEP_GPUS", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "original")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    for name in ("init", "get_device_name", "get_device_properties"):
        monkeypatch.setattr(torch.cuda, name, lambda *a: pytest.fail("GPU access"))
    threads = [1]
    monkeypatch.setattr(torch, "get_num_threads", lambda: threads[0])
    monkeypatch.setattr(torch, "set_num_threads", lambda n: threads.__setitem__(0, n))
    monkeypatch.setattr(torch, "manual_seed", lambda n: None)
    parent = tmp_path / "runs/option-b-capture-v2"
    parent.mkdir(parents=True)
    settings = parent / "settings.json"
    settings.write_text('{"config":{"sampler":{}}}')
    monkeypatch.setattr(live, "SETTINGS_SHA", live.sha(settings))

    def prepare(path, threads):
        assert path.exists() and threads == 4
        os.environ.update(CUDA_VISIBLE_DEVICES="", LIBGL_ALWAYS_SOFTWARE="1", GALLIUM_DRIVER="llvmpipe")
        events.append("software")

    @contextmanager
    def stage(path):
        assert path == tmp_path / "models/praxis-1-droid"
        events.append("stage")
        yield
        events.append("unstage")

    @contextmanager
    def reference(pretiled):
        assert not pretiled
        events.append("reference")
        try:
            yield
        finally:
            events.append("restored")

    def load(root, cfg):
        assert root == tmp_path and cfg == {"sampler": {}}
        assert torch.is_inference_mode_enabled() and torch.get_num_threads() == 40
        assert not single.TILE_U8_PINNED
        events.append("load")
        return NS(device=torch.device("cpu"), embodiment="single_arm",
                  session=lambda **kw: Session(calls, **kw))

    @contextmanager
    def simulation(cfg, task):
        assert task == "lift_cube"
        yield env

    monkeypatch.setattr(live.software_views, "prepare", prepare)
    monkeypatch.setattr(live.software_views, "simulation", simulation)
    monkeypatch.setattr(live.cpu, "configure", lambda path, n: events.append("configure"))
    monkeypatch.setattr(live.cpu, "validate", lambda: events.append("validate"))
    monkeypatch.setattr(live.cpu, "reference", reference)
    monkeypatch.setattr(live.cpu, "load", load)
    monkeypatch.setattr(live, "stage", stage)
    return NS(env=env, calls=calls, events=events, gl=gl, single=single)


def test_pilot_real_record_cache_and_critic_episode(runtime, tmp_path):
    result = live.run(tmp_path)
    assert runtime.calls == [(51290000, 0), (51290001, 21)] + [(51290002, 45)]*4
    assert result["closure"]["first_change"] == 22
    assert result["closure"]["history"] == result["closure_repeat"]["history"]
    assert result["native_replay"]["history"] != result["closure"]["history"]
    assert result["changed_frame_elements"] == 0 and result["changed_latent"]
    assert result["total_live_calls"] == 6 and result["exact_repeat"] and result["position_mm"] > 0
    assert runtime.env.max_ticks == 165 and runtime.single.TILE_U8_PINNED
    folder = tmp_path / "runs/praxis-cpu-live-923"
    assert result == json.loads((folder / "complete.json").read_text())
    assert result["files"] == {name: live.sha(folder/name) for name in ("native.npz", "closure.npz")}
    with pytest.raises(FileExistsError):
        live.run(tmp_path)


def test_stale_observations_fail_even_when_a_call_runs(runtime, tmp_path, monkeypatch):
    monkeypatch.setattr(History, "frozen", True)
    with pytest.raises(RuntimeError, match="policy observation"):
        live.run(tmp_path)
    assert not (tmp_path / "runs/praxis-cpu-live-923/complete.json").exists()
    assert runtime.env.max_ticks == 165 and runtime.single.TILE_U8_PINNED


def test_device_context_caches_load_and_restores_after_failure(runtime, tmp_path):
    before = (runtime.gl.prepare, placement_loop.environment, praxis_device.load, praxis_device.verify)
    with pytest.raises(RuntimeError, match="model root"):
        with live.cpu_loading(tmp_path) as load:
            runtime.gl.prepare(backend="egl", cache_dir=tmp_path)
            torch.set_num_threads(1)
            praxis_device.verify()
            assert torch.get_num_threads() == 40
            assert load(tmp_path)[0] is praxis_device.load(tmp_path)[0]
            load(tmp_path / "different")
    assert before == (runtime.gl.prepare, placement_loop.environment, praxis_device.load, praxis_device.verify)
    assert runtime.events == ["software", "configure", "validate", "reference", "stage",
                              "load", "unstage", "restored"]
    assert runtime.single.TILE_U8_PINNED and os.environ["CUDA_VISIBLE_DEVICES"] == "original"


def test_gpu_allocation_and_wrong_settings_fail_before_load(runtime, tmp_path, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_GPUS", "0")
    with pytest.raises(RuntimeError, match="CPU-only"), live.cpu_loading(tmp_path):
        pytest.fail()
    monkeypatch.delenv("SLURM_JOB_GPUS")
    monkeypatch.setattr(live, "SETTINGS_SHA", "other")
    with pytest.raises(RuntimeError, match="settings"), live.cpu_loading(tmp_path):
        pytest.fail()
    assert not runtime.events


def test_separate_collector_groups(runtime, tmp_path, monkeypatch):
    import critic_scenes
    import timing_live
    import critic_rollouts
    for mod in (critic_scenes, timing_live, critic_rollouts):
        monkeypatch.setattr(mod, "run", lambda *a, **kw: (a, kw))
    for folder in ("contact-scenes-v1", "cpu-root/other", "../cpu-x"):
        with pytest.raises(ValueError):
            live.collect(tmp_path, "critic_scenes", folder)
    assert live.collect(tmp_path, "critic_scenes", "cpu-scenes") == ((tmp_path, "cpu-scenes"), {})
    base = tmp_path / "runs"
    for kind in ("critic_rollouts", "timing_live"):
        args = dict(source="cpu-scenes", panel="cpu-panel", roles=["calibrate"])
        out = "cpu-" + kind
        a, kw = live.collect(tmp_path, kind, out, **args)
        assert a == (tmp_path, base/"cpu-scenes", base/"cpu-panel", base/out)
        assert kw == {"roles": ["calibrate"]}
        with pytest.raises(RuntimeError, match="same CPU"):
            live.collect(tmp_path, kind, out, threads=20, **args)
    (base/"cpu-other").mkdir()
    with pytest.raises(RuntimeError, match="different collector"):
        live.collect(tmp_path, "critic_scenes", "cpu-other")
