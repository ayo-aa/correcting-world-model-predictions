"""Check pooling, alignment, atomic publication and resume on small CPU fixtures."""
import json
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from scripts import record_praxis_research as capture


class Tensor(np.ndarray):
    def permute(self, *axes):
        return self.transpose(*axes)

    def cpu(self):
        return self

    detach = contiguous = float = byte = cpu

    def numpy(self):
        return np.asarray(self)


def test_pooling_uses_current_chunk(monkeypatch):
    calls = []
    model = NS(run_expert_on_taps_k=lambda *a, **kw: calls.append(kw))
    monkeypatch.setitem(sys.modules, "praxis", NS(model=model))
    taps = [np.arange(11, dtype=float).reshape(1, 11, 1).view(Tensor)]
    def step(obs):
        for _ in range(2):
            model.run_expert_on_taps_k(None, taps, noised_span=(1, 8),
                                       frames_per_chunk=2, tokens_per_frame=2, n_chunks=2)
        return obs
    result, features = capture.step_with_features(NS(step=step), NS(obs_dict=lambda: "obs"), 2)
    assert len(calls) == 2 and result == "obs"
    assert features.shape == (2, 1, 2, 1)
    np.testing.assert_array_equal(features[0, 0, :, 0], [5.5, 7.5])


def test_atomic_episode_pause_and_resume(tmp_path, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_END_TIME", raising=False)
    monkeypatch.setattr(capture, "CASES", [("stack_three_blocks", 2000)])
    monkeypatch.setattr(capture, "physical_state", lambda env, bodies: {
        "object_xyz": env.tick, "qpos": env.data.qpos.copy(), "qvel": env.data.qvel.copy(),
    })
    frames = np.zeros((2, 3, 2, 4), np.uint8).view(Tensor)
    session = NS(state=NS(antialias=False, aspect_tol=0), decode_video=lambda r: frames)
    policy = NS(close=lambda: None, session=session, reset=lambda *a: None, canvas_hw=(2, 4))
    cfg = NS(task=NS(), session=NS(seed=0), sampler=NS(num_steps=2), env_config=lambda: NS())
    calls = []

    class Env:
        prompt = "Stack the blocks."
        max_ticks = 3
        model = NS(body=lambda n: NS(id=1), ngeom=0)
        data = NS(contact=[])
        arm = NS(grip_cmd=0)
        task = NS(name="stack_three_blocks", objects=lambda: [NS(name="red")], status=NS(success=False))
        def __init__(self, options):
            self.tick = -1
        def reset(self, seed):
            return self.step()
        def step(self, *args):
            self.tick += 1
            self.data.qpos = np.array([self.tick])
            self.data.qvel = np.ones(1)
            image = np.full((2, 2, 3), self.tick, np.uint8)
            return NS(tick=self.tick, exterior=image, wrist=image, ee_pose=np.zeros(7), grip=0, ik=None)
        def summary(self):
            return {}
        def close(self):
            pass

    class FrameCheck:
        bad_ticks = 0
        def __call__(self, obs):
            pass

    def tile(ext, wrist, *a, **kw):
        return np.concatenate((ext, wrist), 2).transpose(3, 0, 1, 2)[None].view(Tensor)

    modules = {
        "praxis": NS(single_arm=NS(tile_clip=tile, wire_to_arrays=lambda cmds: (np.zeros((2,12)), [0,0]))),
        "praxis.sim.config": NS(to_dict=lambda c: {}),
        "praxis.sim.env": NS(SimEnv=Env),
        "praxis_sim.env": NS(SimEnv=Env),
        "praxis.sim.scene": NS(CONTROL_HZ=15),
        "praxis.sim.loop": NS(
            select_egl_device=lambda d: None, check_model_paths=lambda c: None,
            FrameCheck=FrameCheck, History=lambda: NS(push=lambda obs: None),
            ModelPolicy=NS(from_config=lambda *a: policy),
        ),
        "torch": NS(cuda=NS(get_device_name=lambda: "fixture", max_memory_allocated=lambda: 0,
                            max_memory_reserved=lambda: 0)),
    }
    cfg.render = NS(egl_device=None)
    for key, module in modules.items():
        monkeypatch.setitem(sys.modules, key, module)

    def sample(*args):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("interrupted")
        return NS(seed=0, depth=0, commands=[], action_rows_norm=[], action_rel=[]), np.zeros((2, 3))

    monkeypatch.setattr(capture, "step_with_features", sample)
    episode = tmp_path / "stack_three_blocks-2000"
    with pytest.raises(RuntimeError, match="interrupted"):
        capture.run(cfg, tmp_path)
    assert not episode.exists()
    monkeypatch.setenv("SLURM_JOB_END_TIME", "1")
    assert capture.run(cfg, tmp_path) == 75
    monkeypatch.delenv("SLURM_JOB_END_TIME")
    assert capture.run(cfg, tmp_path) == 0
    assert json.loads((episode / "summary.json").read_text())["ticks"] == 3
    with np.load(episode / "call_001.npz") as record:
        assert record["observed_tick"].tolist() == [2, 3]
        assert record["observed_canvas"][:, 0, 0, 0].tolist() == [2, 3]
        assert record["predicted_canvas"].shape[0] == 1
    assert capture.run(cfg, tmp_path) == 0
    assert len(calls) == 4
    record = json.loads((episode / "summary.json").read_text())
    assert record["replayed_ticks"] == 3 and record["split"] == "pilot"
    path = episode / "call_001.npz"
    with np.load(path) as chunk:
        perturbed = dict(chunk)
    perturbed["qpos"][-1] += 1
    np.savez(path, **perturbed)
    with pytest.raises(AssertionError):
        capture.verify_replay(cfg, episode, record)


def test_concurrent_claims_and_config(tmp_path):
    first, other = tmp_path / "a", tmp_path / "b"
    with capture.lock(first) as worker1, capture.lock(first) as collision, capture.lock(other) as worker2:
        assert worker1 and worker2 and not collision
    with capture.lock(first) as resumed:
        assert resumed
    capture.configure(tmp_path, "same")
    capture.configure(tmp_path, "same")
    with pytest.raises(ValueError):
        capture.configure(tmp_path, "changed")


def test_scene_splits_are_disjoint():
    assert len(set(capture.CASES)) == len(capture.CASES) == 88
    assert {capture.SPLIT[s] for _, s in capture.CASES[:8]} == {"pilot"}
    assert len(capture.SPLIT) == 44
    for task in capture.TASKS:
        for split, seeds in capture.SEEDS.items():
            assert {s for t, s in capture.CASES if t == task and capture.SPLIT[s] == split} == set(seeds)
