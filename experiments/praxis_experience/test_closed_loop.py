"""Exercise the entire closed-loop record, resume and audit using a deterministic arm."""
from types import SimpleNamespace as NS
from pathlib import Path
import sys
import shutil

import numpy as np
import pytest

import closed_loop as runner
from loop_plan import conditions, trials, sources, regime
from loop_score import audit, match


class History:
    def push(self, o):
        self.latest = o

    def obs_dict(self):
        return {"hand": self.latest.ee_pose, "tick": self.latest.tick}


class CameraCheck:
    bad_ticks = 0

    def __call__(self, obs):
        assert obs.exterior is not None and obs.wrist is not None


class Arm:
    def __init__(self, hit):
        self.hit, self.max_ticks = hit, 69
        self.cameras = NS(renderer="mock")
        self.prompt = "move"
        self.colors = np.zeros((288, 512, 3), np.uint8)
        self.colors[:, :24] = 150

    def reset(self, scene):
        self.scene, self.tick, self.grips = scene, 0, []
        self.data = NS(qpos=np.zeros(7), qvel=np.zeros(7))
        return self.observe()

    def step(self, pose, grip):
        self.tick += 1
        self.grips.append(grip)
        self.data.qvel[:3] = pose[:3] - self.data.qpos[:3]
        self.data.qpos[:3] = pose[:3]
        return self.observe()

    def observe(self):
        ok = self.hit is not None and self.tick >= self.hit
        return NS(ee_pose=self.data.qpos.copy(), grip=self.grips[-1] if self.grips else 0.,
                  exterior=self.colors, wrist=self.colors, status=NS(success=ok), tick=self.tick)

    def summary(self):
        return dict(ticks=self.tick, success=self.hit is not None, success_tick=self.hit,
                    bad_rows=0, ik_misses=0, object_off_table=False)


def policy(session, obs, seed, memo):
    k = session.state.chunk_index
    session.state.chunk_index += 1
    digest = runner.observation_hash(obs, session.state.prompt, seed)
    a = np.ones((1, 6, 40), np.float32)*k
    if memo is not None:
        assert digest == memo[0]
        np.testing.assert_array_equal(a, memo[1])
    n = 21 if not k else 24
    pose = np.zeros((n, 13))
    pose[:, :3] = [.42, float(obs["hand"][1]), .31]
    pose[:, 3:12] = np.eye(3).ravel()
    pose[:, 12] = np.arange(n)/250.
    return digest, a, pose, min(k, 1)


@pytest.mark.parametrize("hit", [None, 10, 44, 62])
def test_pair_resume_and_verify_commands(tmp_path, monkeypatch, hit):
    monkeypatch.setitem(sys.modules, "praxis.sim.loop", NS(History=History, FrameCheck=CameraCheck))
    monkeypatch.setattr(runner, "initial_hash", lambda sim: "state")
    monkeypatch.setattr(runner, "policy_call", policy)
    monkeypatch.setenv("SLURM_JOB_ID", "55")
    monkeypatch.setattr(shutil, "disk_usage", lambda x: NS(free=15*1024**3))
    session = lambda **kw: NS(state=NS(chunk_index=0, antialias=True, prompt=kw["prompt"]))
    pipe = NS(session=session)
    case = trials()[0]
    prior = dict(methods=("raw", "anchor_active", "oracle"), beta=np.zeros((32, 6, 3, 6)),
                 probes=-np.ones((32, 6, 3, 3), int), settings=np.arange(11900, 11932))
    coef, _ = regime(11900+case.index, case.family)
    prior["beta"][case.index, 1, 2] = coef
    prior["beta"][case.index, 1, 1] = coef*.9
    prior["probes"][case.index, 1, 1] = [0, 7, -1]
    root = tmp_path
    (root/"state").mkdir()
    pairs = []
    for method in ("raw", "anchor_active"):
        arm = Arm(hit)
        correction, plant = conditions(prior, case, method)
        args = (root, "signature", root, pipe, arm, case, correction, plant, method, 1000.)
        with monkeypatch.context() as p:
            p.setattr(runner.time, "time", lambda: 1000. if arm.tick else 0.)
            assert not runner.episode(*args)
        store = root / case.file(method)
        assert (root/"state"/store.name).is_file() and not store.exists()
        with monkeypatch.context() as p:
            p.setattr(runner.time, "time", lambda: 0.)
            assert runner.episode(*args)
            assert runner.episode(*args)
        assert not (root/"state"/store.name).exists()
        with np.load(store, allow_pickle=False) as f:
            np.testing.assert_array_equal(f["poses"][:, 12], f["grip"][1:])
            assert f["timing"][0, 2] == 1 and f["timing"][1, 2] == 0
            assert int(f["steps"][:, 1].sum()) == min(69, hit+15 if hit else 69)
        pairs.append(audit(store, case, method, prior, sources(), "signature"))
    match(*pairs)
    assert pairs[0].record["target_mean_mm"] > pairs[1].record["target_mean_mm"]


def test_only_setup_pairs_report_mismatches_without_halting():
    from loop_score import Episode, qualify
    from dataclasses import replace
    a = Episode(dict(method="raw", job="332"), "aa", np.zeros((1, 6, 40)),
                np.zeros((21, 13)), "setup", 117)
    v = a.poses0.copy()
    v[:, 0] += .012
    b = replace(a, record=dict(method="context", job="221"), poses0=v)
    conflicts = []
    for i in (0, 32):
        with pytest.raises(AssertionError):
            qualify(a, b, trials()[i], conflicts)
    assert not conflicts
    assert not qualify(a, b, trials()[90], conflicts)
    assert len(conflicts) == 1 and conflicts[0]["mean_mm"] == pytest.approx(12.)
    with pytest.raises(ValueError):
        qualify(a, replace(b, input0="bb"), trials()[90], conflicts)
    assert qualify(a, a, trials()[0], conflicts)
