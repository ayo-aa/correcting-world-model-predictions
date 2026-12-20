"""Match NVIDIA's deterministic LIBERO evaluator at Cosmos Policy 18a2acc."""

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from importlib.util import find_spec
import json
import os
from pathlib import Path
import random

import numpy as np


@dataclass(frozen=True)
class Task:
    suite: str
    name: str
    horizon: int


TASKS = {
    "pickup": Task("libero_object", "pick_up_the_alphabet_soup_and_place_it_in_the_basket", 280),
    "push": Task("libero_goal", "push_the_plate_to_the_front_of_the_stove", 300),
    "drawer": Task("libero_goal", "open_the_middle_drawer_of_the_cabinet", 300),
}
CHUNK = 16
SETTLE = 10
RESET_SEED = 0


def init_libero_environment() -> Path:
    """Create LIBERO's default YAML before importing the interactive package."""
    directory = Path(os.environ.get("LIBERO_CONFIG_PATH", "~/.libero")).expanduser().resolve()
    os.environ["LIBERO_CONFIG_PATH"] = str(directory)
    target = directory / "config.yaml"
    if target.is_file():
        return target
    spec = find_spec("libero")
    if spec is None or not spec.submodule_search_locations:
        raise ImportError("Install the LIBERO dependency group before running the simulator")
    root = Path(next(iter(spec.submodule_search_locations))) / "libero"
    if not (root / "init_files").is_dir():
        raise FileNotFoundError(f"Missing native LIBERO initial states in {root}")
    assets = root / "assets"
    if not assets.is_dir():
        assets = Path.home() / ".cache/libero/assets"
    paths = dict(benchmark_root=root, bddl_files=root / "bddl_files", init_states=root / "init_files",
                 datasets=root.parent / "datasets", assets=assets)
    directory.mkdir(parents=True, exist_ok=True)
    # YAML accepts quoted JSON strings, including paths with spaces.
    with target.open("x") as stream:
        for key, path in paths.items():
            stream.write(f"{key}: {json.dumps(str(path))}\n")
    return target


def prepare_observation(raw):
    """Apply the stock vertical flip before the backend's JPEG transform."""
    obs = {}
    for src, dst in (("agentview_image", "primary_image"), ("robot0_eye_in_hand_image", "wrist_image")):
        pixels = np.asarray(raw[src])
        if pixels.dtype != np.uint8 or pixels.shape != (256, 256, 3):
            raise ValueError(f"Invalid LIBERO camera {src}: {pixels.dtype} {pixels.shape}")
        obs[dst] = np.flipud(pixels).copy()
    obs["proprio"] = np.concatenate([raw[k] for k in
                                     ("robot0_gripper_qpos", "robot0_eef_pos", "robot0_eef_quat")])
    if obs["proprio"].shape != (9,) or not np.isfinite(obs["proprio"]).all():
        raise ValueError("Invalid LIBERO gripper position, end-effector position or quaternion")
    return obs


def digest(array):
    a = np.ascontiguousarray(array)
    return sha256(f"{a.dtype}:{a.shape}:".encode() + a.tobytes()).hexdigest()


@dataclass
class StepResult:
    frames: list
    states: np.ndarray
    success: bool
    reason: str | None

    @property
    def complete(self):
        return len(self.frames) == CHUNK


class Episode:
    def __init__(self, env, task, initial, *, seed_step=None):
        self.env = env
        self.task = task
        self.steps = 0
        self.success = False
        env.seed(RESET_SEED)
        random.seed(RESET_SEED)
        np.random.seed(RESET_SEED)
        self.seed_step = seed_step
        if seed_step is None:
            env.reset()
        else:
            # LIBERO 0.1.1's reset wrapper suppresses every error in a finally block.
            # Retry only failed random placements, while propagating renderer failures.
            from robosuite.utils.errors import RandomizationError

            for attempt in range(10):
                try:
                    seed_step(RESET_SEED + attempt)
                    env.env.reset()
                    break
                except RandomizationError:
                    if attempt == 9:
                        raise
        env.set_init_state(initial.copy())
        for _ in range(SETTLE):
            if self.seed_step:
                self.seed_step(RESET_SEED)
            raw, _, done, _ = env.step([0, 0, 0, 0, 0, 0, -1])
            if done:
                raise RuntimeError("The task ended during the ten settling steps")
        self.observation = prepare_observation(raw)

    def state(self):
        state = np.asarray(self.env.get_sim_state()).copy()
        if state.ndim != 1 or not np.isfinite(state).all():
            raise ValueError("Nonfinite or malformed LIBERO state")
        return state

    @property
    def finished(self):
        return self.success or self.steps >= self.task.horizon

    def step(self, actions):
        if self.finished:
            raise RuntimeError("The episode has ended")
        actions = np.asarray(actions)
        if actions.shape != (CHUNK, 7) or not np.isfinite(actions).all():
            raise ValueError("Cosmos must return 16 finite seven-dimensional commands")
        frames, states = [], [self.state()]
        for i, command in enumerate(actions):
            if self.seed_step and i:
                self.seed_step(RESET_SEED)
            # Stock get_action already unnormalizes the complete action, including the gripper.
            raw, _, done, _ = self.env.step(command.tolist())
            self.steps += 1
            self.observation = prepare_observation(raw)
            frames.append(self.observation)
            states.append(self.state())
            self.success = bool(done)
            if self.finished:
                break
        reason = None
        if len(frames) < CHUNK:
            reason = "early_success" if self.success else "episode_limit"
        return StepResult(frames, np.stack(states), self.success, reason)


class LiberoSimulator:
    def __init__(self):
        init_libero_environment()
        from libero.libero import benchmark

        self.tasks, self.states = {}, {}
        for key, task in TASKS.items():
            suite = benchmark.get_benchmark_dict()[task.suite]()
            index = suite.get_task_names().index(task.name)
            self.tasks[key] = suite.get_task(index)
            self.states[key] = np.asarray(suite.get_task_init_states(index))
            if self.tasks[key].language != task.name.replace("_", " "):
                raise ValueError(f"Unexpected LIBERO instruction for {key}")

    @contextmanager
    def start(self, name, index):
        from cosmos_policy.experiments.robot.libero.libero_utils import get_libero_env
        from cosmos_policy.utils.utils import set_seed_everywhere

        set_seed_everywhere(RESET_SEED)
        env, _ = get_libero_env(self.tasks[name], "cosmos", resolution=256)
        try:
            yield Episode(env, TASKS[name], self.states[name][index], seed_step=set_seed_everywhere)
        finally:
            env.close()
