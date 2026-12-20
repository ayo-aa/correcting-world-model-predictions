"""Exercise control, source-only selection, media and exact replay without loading CUDA."""

from contextlib import contextmanager
from dataclasses import replace
import shutil
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from nndl_research.cosmos import experiment as driver
from nndl_research.cosmos.simulator import Episode, TASKS, prepare_observation


def raw(x):
    pixels = np.broadcast_to(np.arange(256, dtype=np.uint8)[:, None, None], (256, 256, 3))
    return {"agentview_image": pixels, "robot0_eye_in_hand_image": 255 - pixels,
            "robot0_gripper_qpos": [x, 1], "robot0_eef_pos": [2, 3, 4], "robot0_eef_quat": [5, 6, 7, 8]}


class ControlledEnv:
    """Integrate one action component, then declare success at a specified control tick."""
    def __init__(self, success_at=21):
        self.success_at = success_at
        self.calls = []

    def seed(self, seed):
        self.seed_value = seed

    def reset(self):
        self.calls.clear()

    def set_init_state(self, state):
        self.x = float(state[0])

    def get_sim_state(self):
        return np.array([self.x, len(self.calls)])

    def step(self, command):
        self.calls.append(command)
        self.x += command[0]
        return raw(self.x), 0, len(self.calls) == 10 + self.success_at, {}


def test_stock_views_and_raw_command_replay():
    obs = prepare_observation(raw(0))
    assert np.array_equal(obs["proprio"], np.arange(9))
    assert obs["primary_image"][0, 100, 0] == 255 and obs["wrist_image"][0, 100, 0] == 0
    env = ControlledEnv()
    episode = Episode(env, TASKS["pickup"], np.array([0.0]))
    assert env.seed_value == 0 and env.calls == [[0, 0, 0, 0, 0, 0, -1]] * 10
    commands = np.linspace(-1.2, 1.3, 16 * 7).reshape(16, 7)
    full = episode.step(commands)
    assert full.complete and full.states.shape == (17, 2)
    assert env.calls[10:] == commands.tolist()
    last = episode.step(commands)
    assert last.success and last.reason == "early_success" and not last.complete
    assert env.calls[26:] == commands[:5].tolist()
    with pytest.raises(RuntimeError, match="ended"):
        episode.step(commands)


@pytest.mark.parametrize("end,success,reason", [(16, True, None), (35, False, "episode_limit")])
def test_command_boundary_and_native_horizon(end, success, reason):
    env = ControlledEnv(end)
    episode = Episode(env, replace(TASKS["push"], horizon=18), np.array([1]))
    with pytest.raises(ValueError, match="commands"):
        episode.step(np.full((16, 7), np.nan))
    while not episode.finished:
        result = episode.step(np.zeros((16, 7)))
    assert result.success == success and result.reason == reason
    assert episode.steps == min(end, 18)


class Simulator:
    def __init__(self, success_at=21):
        self.success_at = success_at
        self.states = {name: np.arange(50, dtype=float)[:, None] + 100 * i for i, name in enumerate(TASKS)}
        self.starts = []

    @contextmanager
    def start(self, name, index):
        self.starts.append((name, index))
        yield Episode(ControlledEnv(self.success_at), TASKS[name], self.states[name][index])


class LinearBackend:
    """The execution depends on the weight, which changes only at full training endpoints."""
    def __init__(self):
        self.weight = 0
        self.updates = []
        self.evals = []
        self.queries = []
        self.probe_delta = 1.0

    def reset(self, seed):
        self.weight = 0

    def predict(self, observation, task, seed, *, corrected):
        weight = self.weight if corrected else 0
        self.queries.append((task, weight, observation["proprio"][0], seed))
        return SimpleNamespace(actions=np.full((16, 7), weight / 16),
                               future_main=observation["primary_image"],
                               future_wrist=observation["wrist_image"],
                               future_proprio=observation["proprio"], replay=(weight, observation["proprio"][0]))

    def prepare_images(self, obs):
        return obs["wrist_image"], obs["primary_image"]

    def evaluate(self, replay, endpoint):
        weight, x = replay
        assert endpoint["proprio"][0] == x + weight
        self.evals.append(replay)
        return {"loss": (weight - 2)**2, "latent_mse": (weight - 2)**2, "proprio_mse": weight**2}

    def train_step(self, replay, endpoint):
        result = self.evaluate(replay, endpoint)
        self.updates.append(replay)
        self.weight += 1
        return result

    def probe(self, replay, endpoint):
        return dict(frozen_base=1, grad_norm=1, up_weight_norm=1,
                    action_max_abs_delta=self.probe_delta, zero_replay_max_abs_delta=0)

    def save(self, path):
        path.write_text(str(self.weight))

    def load(self, path):
        self.weight = int(path.read_text())


PLAN = driver.Plan(train_scenes=2, validation_scenes=1, test_scenes=1, max_updates=4,
                   seeds=(0,), regimes=("both",))


@pytest.fixture
def no_video(monkeypatch):
    @contextmanager
    def discard(path, shape, fps):
        def append(frame):
            assert np.asarray(frame).shape == (*shape, 3)
        yield append
    monkeypatch.setattr(driver, "movie", discard)


def test_native_allocation_and_duplicate_detection(tmp_path):
    sim, plan = Simulator(), driver.Plan()
    groups = plan.allocation(sim.states)
    assert tuple(groups["drawer"]) == ("test",)
    assert [len(groups["push"][key]) for key in ("train", "validation", "test")] == [20, 5, 25]
    exp = driver.Experiment(tmp_path, sim, LinearBackend(), plan)
    for sources in driver.SOURCES.values():
        assert sum(len(exp.update_indices(name, i, sources)) for name in sources for i in range(20)) == 128
    with pytest.raises(ValueError, match="Existing"):
        driver.Experiment(tmp_path, sim, LinearBackend(), replace(plan, sampling_seed=12))
    with pytest.raises(ValueError, match="51 native"):
        replace(plan, test_scenes=26).allocation(sim.states)
    sim.states["drawer"][25] = sim.states["push"][0]
    with pytest.raises(ValueError, match="duplicate"):
        plan.allocation(sim.states)


def test_source_selection_and_sealed_test_then_idempotent_resume(tmp_path, no_video):
    sim, model = Simulator(), LinearBackend()
    runner = driver.Experiment(tmp_path, sim, model, PLAN)
    runner.run("train")
    assert model.updates == [(0, 0), (1, 100), (2, 1), (3, 101)]
    assert all(task != "drawer" and index != 3 for task, index in sim.starts)
    folder = tmp_path / "both/seed_0"
    choice = driver.read(folder / "selection.json")
    assert choice["selected"]["updates"] == {"pickup": 1, "push": 1}
    assert choice["selected_minus_frozen"] == -4
    assert model.weight == 2
    runner.run("all")
    assert sim.starts[-6:-4] == [("drawer", 3)] * 2
    results = driver.read(folder / "results.json")
    assert results["complete"]
    assert results["regime"] == "both" and results["adapter_seed"] == 0
    assert results["sampling_seed"] == PLAN.sampling_seed
    assert results["comparison"]["scene_key"] == ["task", "index", "initial_sha256"]
    assert results["comparison"] == driver.read(tmp_path / "manifest.json")["comparison"]
    test = folder / "test/drawer/3"
    assert driver.read(test / "pair.json")["command_mae_by_chunk"] == [2 / 16]
    assert driver.read(test / "chunk_001/record.json") == dict(
        executed=5, success=True, censored="early_success", metrics=None, update=None)
    with np.load(test / "chunk_001/arrays.npz") as data:
        assert len(data["executed_actions"]) == 5
        assert len(data["actions"]) == 16
        assert data["actual_proprio"][0] == 205.625
    n = len(model.queries)
    runner.run("all")
    assert len(model.queries) == n
    (folder / choice["selected"]["checkpoint"]).write_text("5")
    with pytest.raises(ValueError, match="changed"):
        runner.run("all")


def test_matched_prefix_first_chunk_and_full_rollout_have_distinct_denominators(tmp_path, no_video):
    def episode(folder, index, losses):
        rows = [dict.fromkeys(driver.METRICS, x) for x in losses]
        driver.write_json(folder / "episode.json", dict(
            task="push", index=index, initial_sha256=str(index), sampling_seed=195,
            settled_sha256="settled", observation_sha256={"proprio": "same"},
            steps=16 * len(rows) + 2, complete_chunks=len(rows), success=True, mean=driver.means(rows),
        ))
        pixels = np.zeros((224, 224, 3), dtype=np.uint8)
        actions = np.zeros((16, 7))
        for i, row in enumerate(rows):
            path = folder / f"chunk_{i:03d}"
            driver.write_json(path / "record.json", {"metrics": row})
            np.savez_compressed(path / "arrays.npz", actions=actions, executed_actions=actions,
                                future_main=pixels, future_wrist=pixels, target_main=pixels,
                                target_wrist=pixels)
        return folder

    def pair(index, frozen, corrected):
        root = tmp_path / str(index)
        return driver.paired_report(episode(root / "base", index, frozen),
                                    episode(root / "adapter", index, corrected))

    one = pair(1, [1, 3, 20], [2, 6])
    assert one["frozen_metrics"]["loss"] == 2 and one["corrected_metrics"]["loss"] == 4
    assert one["matched_metric_delta"]["loss"] == 2
    assert one["first_chunk"]["delta"]["loss"] == 1
    assert one["full_rollout"]["frozen"]["loss"] == 8
    two = pair(2, [6], [2, 10])
    early = pair(3, [1], [])
    assert early["matched_full_chunks"] == 0 and early["first_chunk"] is None
    assert early["frozen_metrics"] is None and early["corrected_metrics"] is None
    total = driver.summarize([one, two, early])
    assert total["scenes"] == total["both_success"] == 3
    assert total["paired_scenes_with_metrics"] == 2 and total["matched_full_chunks"] == 3
    assert total["frozen_mean"]["loss"] == 4 and total["corrected_mean"]["loss"] == 3
    assert total["matched_metric_delta"]["loss"] == -1
    assert total["first_chunk"]["delta"]["loss"] == -1.5
    assert total["full_rollout"]["frozen_scenes"] == 3
    assert total["full_rollout"]["corrected_scenes"] == 2
    assert total["full_rollout"]["frozen"]["loss"] == 5
    assert total["full_rollout"]["corrected"]["loss"] == 5
    assert driver.summarize([early])["matched_metric_delta"] is None


def test_mid_episode_pause_replays_commands_and_restores_optimizer(tmp_path, no_video):
    sim, model = Simulator(33), LinearBackend()
    folder = tmp_path / "partial"
    runner = driver.Experiment(tmp_path, sim, model, PLAN, stop=lambda: len(model.updates) == 1)
    with pytest.raises(driver.Pause):
        runner.rollout(folder, "pickup", 0, corrected=True, updates=(0, 1))
    assert (folder / "chunk_000/adapter.pt").exists() and not (folder / "episode.json").exists()
    new_model = LinearBackend()
    other = driver.Experiment(tmp_path, sim, new_model, PLAN)
    row = other.rollout(folder, "pickup", 0, corrected=True, updates=(0, 1))
    assert row["steps"] == 33 and row["updates"] == 2
    assert new_model.updates == [(1, 0)] and new_model.weight == 2
    assert [q[2] for q in new_model.queries] == [0, 1]


def test_reject_failed_action_probe_before_training(tmp_path, no_video):
    model = LinearBackend()
    model.probe_delta = 0
    with pytest.raises(RuntimeError, match="coupling"):
        driver.Experiment(tmp_path, Simulator(), model, PLAN).run("all")
    assert not model.updates and not (tmp_path / "pilot/qualified.json").exists()


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="Requires a local FFmpeg binary")
def test_pilot_renders_real_mp4_and_full_endpoint_png(tmp_path):
    driver.Experiment(tmp_path, Simulator(), LinearBackend(), PLAN).run("pilot")
    for name in ("stock/execution.mp4", "zero/paired_endpoints.mp4"):
        data = (tmp_path / "pilot" / name).read_bytes()
        assert data[4:8] == b"ftyp" and len(data) > 1000
    with Image.open(tmp_path / "pilot/zero/paired_first_endpoint.png") as image:
        assert image.size == (1024, 584)
        assert image.getpixel((20, 36)) == (255, 255, 255)
