"""Verify the CPU simulator comparisons against unbranched command execution."""

import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("praxis_sim")
from scripts import praxis_cpu_actions as cpu


@pytest.fixture
def env_for_task():
    root = Path(__file__).resolve().parents[1]
    config = root / "vendor/praxis-1-oss/configs/sim_droid.yaml"
    assets = Path(os.environ.get("PRAXIS_SIM_CACHE", root / "assets"))
    if not config.exists() or not assets.exists():
        pytest.skip("The simulator config and cached assets are required")
    return lambda task: cpu.SimEnv(cpu.settings(config, assets, task))


@pytest.mark.parametrize("task", [cpu.PEG, cpu.STACK])
def test_direct_execution_matches_restored_alternative(env_for_task, task):
    with env_for_task(task) as env:
        assert env.cameras is None
        plan = cpu.placements(env, 2100, "train")
        record = cpu.run_group(env, 2100, "train", 1.0, plan)
        assert record["commands"].shape[0] == 5
        assert record["commands"].shape[1] + 1 == record["qpos"].shape[1]
        assert not record["held_out_action"].any()
        for label in ("object_xyz", "object_quat_wxyz", "qpos", "qvel", "joint_target"):
            assert np.all(record[label][:, 0] == record[label][0, 0])
        command = record["commands"][-1]
        assert np.any(command[:, :2] != record["commands"][0, :, :2])
        assert np.all(command[:, 2:] == record["commands"][0, :, 2:])
        env.reset(2100)
        for row in record["prefix"]:
            env.step(row[:12], float(row[12]))
        np.testing.assert_array_equal(
            cpu.integration_state(env), record["branch_state"]
        )
        for i, row in enumerate(command, start=1):
            env.step(row[:12], float(row[12]))
            np.testing.assert_array_equal(env.data.qpos, record["qpos"][-1, i])
            np.testing.assert_array_equal(env.data.qvel, record["qvel"][-1, i])
            assert env.task.status.success == record["success"][-1, i]


def test_mass_and_split_isolation(env_for_task):
    assert set(cpu.SEEDS["train"]).isdisjoint(cpu.SEEDS["eval"])
    with env_for_task(cpu.PEG) as env:
        original_mass = env.model.body_mass.copy()
        original_inertia = env.model.body_inertia.copy()
        plan = cpu.placements(env, 2200, "eval")
        with pytest.raises(ValueError, match="different split"):
            cpu.run_group(env, 2200, "train", 1.0, plan)
        with pytest.raises(ValueError, match="different split"):
            cpu.run_group(env, 2100, "train", 2.0, plan)
        heavier = cpu.run_group(env, 2200, "eval", 2.0, plan)
        nominal = cpu.run_group(env, 2200, "eval", 1.0, plan)
        np.testing.assert_array_equal(original_mass, env.model.body_mass)
        np.testing.assert_array_equal(original_inertia, env.model.body_inertia)
        np.testing.assert_array_equal(heavier["commands"], nominal["commands"])
        np.testing.assert_array_equal(
            heavier["moving_body_mass_kg"], 2 * nominal["moving_body_mass_kg"]
        )
        assert heavier["held_out_mass"] and not nominal["held_out_mass"]
        assert np.flatnonzero(heavier["held_out_action"]).tolist() == [5]
        assert np.any(heavier["qvel"] != nominal["qvel"])


def test_boundary_uses_finer_training_actions_only(env_for_task):
    with env_for_task(cpu.PEG) as env:
        with pytest.raises(ValueError):
            cpu.placements(env, 2200, "eval", boundary=True)
        plan = cpu.placements(env, 2100, "train", boundary=True)
        assert len(plan[1]) == 12
        np.testing.assert_allclose(np.unique(abs(plan[2][:, 1])), np.arange(8, 14) / 1000)
        case = cpu.run_group(env, 2100, "train", 1.0, plan)
        assert not case["held_out_action"].any()
        assert np.all(case["qpos"][:, 0] == case["qpos"][0, 0])
