"""Allocation, treatment and resume checks that require no native inference."""
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import critic_rollouts as c


def manifests(tmp_path):
    source, panel = tmp_path/"source", tmp_path/"panel"
    source.mkdir()
    panel.mkdir()
    rows, pairs = [], []
    for i, role in enumerate(("fit", "fit", "select", "fresh", "calibrate")):
        name = f"{role}-{i}-task.npz"
        (source/name).write_bytes(f"source-{i}".encode())
        (panel/name).write_bytes(f"panel-{i}".encode())
        rows.append(dict(file=name, sha=c.sha(source/name), role=role, task="task", scene=i))
        pairs.append(dict(file=name, sha=c.sha(panel/name)))
    c.write_json(source/"complete.json", dict(settings=c.SETTINGS_SHA, rows=rows))
    c.write_json(panel/"complete.json", dict(settings=c.SETTINGS_SHA, paths=c.sha(source/"complete.json"),
        program=c.sha(c.Path(c.__file__).with_name("contact_panel.py")), roles=["fit", "select", "fresh", "calibrate"], rows=pairs))
    return source, panel


def test_shards_partition_whole_scenes_and_preserve_roles(tmp_path):
    source, panel = manifests(tmp_path)
    all_rows, _ = c.select_rows(source, panel, ["fit", "select"])
    pieces = [c.select_rows(source, panel, ["select", "fit"], j, 4)[0] for j in range(4)]
    assert sorted(r["scene"] for part in pieces for r in part) == sorted(r["scene"] for r in all_rows)
    assert len({r["scene"] for part in pieces for r in part}) == len(all_rows)
    assert {r["role"] for r in all_rows} == {"fit", "select"}
    fresh, _ = c.select_rows(source, panel, ["fresh"])
    assert [r["scene"] for r in fresh] == [3]
    assert c.select_rows(source, panel, ["fit", "select"], 0, 1, 1)[0] == all_rows[:1]


def test_changed_source_is_rejected(tmp_path):
    source, panel = manifests(tmp_path)
    (source/"fit-0-task.npz").write_bytes(b"changed")
    with pytest.raises(AssertionError):
        c.select_rows(source, panel, ["fit"])


def test_episode_adapter_accepts_training_task_and_restores_global(monkeypatch):
    original = object()
    fake = SimpleNamespace(extract=original)
    env = SimpleNamespace(task=SimpleNamespace(name="cube_in_tray", hold_ticks=3), prompt="Place the cube.")
    def execute(value):
        assert value is env
        desc = fake.extract(env, ["cube"])
        assert (desc.task, desc.hold, desc.objects) == ("cube_in_tray", 3, ("cube",))
        return "result"
    fake.episode = execute
    monkeypatch.setitem(sys.modules, "placement_loop", fake)
    assert c.episode(env) == "result"
    assert fake.extract is original
    fake.episode = lambda *_: (_ for _ in ()).throw(RuntimeError("interruption"))
    with pytest.raises(RuntimeError):
        c.episode(env)
    assert fake.extract is original


def test_only_chosen_window_changes_grip_and_friction():
    env = SimpleNamespace(task=SimpleNamespace(_pad_ids={1: "left", 3: "right"}),
                          model=SimpleNamespace(geom_friction=np.ones((4, 3))))
    choice = c.Trial(env, 33, 2, 5)
    request = np.zeros((12, 13))
    request[:, 12] = .5
    for tick in (21, 33, 45):
        commands, action, *_ = choice.select("test", None, None, request, [], np.zeros((tick, 13)), None, None, None)
        np.testing.assert_array_equal(commands[:, :12], request[:, :12])
        assert action == (5 if tick == 33 else 0)
        assert env.model.geom_friction[1, 0] == (1. if tick < 33 else 1.6)
        if tick != 33:
            np.testing.assert_array_equal(commands, request)


def test_retention_distinguishes_late_success_and_temporary_loss(monkeypatch):
    monkeypatch.setattr(c, "check_branch", lambda *args: dict(hit=5, retained=True))
    data = dict(physical=np.zeros((20, 13)), conditions=np.ones(21, dtype=bool))
    data["conditions"][10] = False
    result = c.check({"role": "select"}, data, {"role": "select"}, None, 0, 1, 0)
    assert result["continuous_retention"] is False and result["late_success"] is False
    data["physical"] = data["physical"][:10]
    result = c.check({"role": "select"}, data, {"role": "select"}, None, 0, 1, 0)
    assert result["continuous_retention"] is None and result["late_success"] is True


def test_interrupted_save_is_replaceable_and_preserves_metadata(tmp_path):
    file = tmp_path/"episode.npz"
    file.with_suffix(".partial").write_bytes(b"unfinished")
    c.save_rollout(file, {"role": "fit"}, {"commands": np.zeros((12, 13))})
    assert not file.with_suffix(".partial").exists()
    with np.load(file, allow_pickle=False) as z:
        assert json.loads(str(z["metadata"]))["role"] == "fit"
        assert z["commands"].shape == (12, 13)


def test_group_defaults_keep_fresh_and_calibration_separate(tmp_path):
    source, panel, roles = c.group_inputs(tmp_path, "fresh")
    assert source.name == "critic-scenes-v1" and panel.name == "contact-fresh-v1" and roles == ["fresh"]
    assert c.group_inputs(tmp_path, "calibrate")[2] == ["calibrate"]


def test_setup_ignores_outcomes_and_uses_first_available_trigger(tmp_path):
    source, panel = tmp_path/"s", tmp_path/"p"
    source.mkdir()
    panel.mkdir()
    file = "fit-123-cube.npz"
    meta = dict(task="cube", scene=123, role="fit", world=0, method="native")
    u = np.zeros((57, 13))
    c.save_rollout(source/file, meta, dict(original=u, physical=u, qpos=np.zeros((58, 1)),
        qvel=np.zeros((58, 1)), latent=np.zeros(1), images=np.zeros(1), inputs=np.zeros(1), steps=np.zeros((1, 4))))
    h = np.zeros((3, 7, 11))
    obj = np.zeros((3, 7, 1, 3))
    commands = np.zeros((3, 6, 12, 13))
    commands[1, :, :, 12] = .6
    # The later state is unusable and must never influence the first trigger.
    commands[2] = np.nan
    obj[2] = np.nan
    np.savez(panel/file, source=c.sha(source/file), task="cube", scene=123,
        settings=c.LEVELS, menu=c.LABELS, tick=[21, 33, 45], already=[False, False, False],
        prior_hand=h, prior_obj=obj, requested=commands, obj=np.full((1,), np.nan))
    row = dict(file=file, sha=c.sha(source/file), panel_sha=c.sha(panel/file), task="cube", scene=123, role="fit")
    _, _, tick = c.setup(source, panel, row)
    assert tick == 33
