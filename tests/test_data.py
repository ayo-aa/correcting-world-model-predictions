import numpy as np
import pytest
from nndl_research.data import (Record, claim_training_batch, load_record, paired_success,
                                save_record, trajectory_scores, validate_cohort, validate_record)


def example(task="lift", identity="trial"):
    m = dict.fromkeys(("family_id", "instruction", "target_id", "query_target_id", "label_target_id",
                       "landmark", "camera_id", "calibration_id", "base_checkpoint", "adapter_revision",
                       "tracker_revision", "preprocessing_revision", "scene_revision", "visibility_rule",
                       "termination_reason", "failure_reason"), "fixture")
    m.update(schema_version=1, start_id=identity, sampling_seed=0, native_horizon=3, image_hw=[3, 4],
             generation_status="generated", attempt_id=identity, split="train", task=task, forecast_phase="pre",
             success=False, goal_distance=0.2, hz=10, sampler_settings={"steps": 2})
    a = {}
    for kind in ("scene", "sampling"):
        m.update({kind+"_status": "complete", kind+"_state_fields": [kind+"_values"],
                  kind+"_state_format": "test fixture v1"})
        a[kind+"_values"] = np.ones(3)
    image = np.zeros((3, 3, 4, 3), dtype=np.uint8)
    a.update(forecast_rgb=image, pre_rgb=image[:2], post_rgb=image[:2], history_exterior_rgb=image[:1],
             history_wrist_rgb=image[:1], history_pose=np.ones((1, 7)), history_grip=np.ones(1),
             history_tick=np.array([10]), command_pose=np.ones((3, 12)), command_grip=np.ones(3),
             command_tick=np.arange(10, 13), pre_tick=np.arange(10, 12), post_tick=np.arange(11, 13),
             forecast_tick=np.arange(10, 13), executed_row=np.arange(2), query_xy_px=np.ones(2),
             target_xyz=np.ones((2, 3)), target_xy_px=np.ones((2, 2)), world_to_pixel=np.eye(3, 4),
             contact=np.zeros(2, bool), executed_visible=np.ones(2, bool))
    return Record(m, a)


def test_roundtrip_and_incomplete(tmp_path):
    r = example()
    r.metadata.update(scene_status="incomplete", scene_incomplete_reason="controller state unavailable")
    save_record(tmp_path / "attempt", r)
    assert not load_record(tmp_path / "attempt").metadata["success"]
    with pytest.raises(ValueError, match="Incomplete scene"):
        load_record(tmp_path / "attempt", require_replay=True)
    with pytest.raises(FileExistsError):
        save_record(tmp_path / "attempt", r)


@pytest.mark.parametrize("field,value", [
    ("post_tick", np.arange(10, 12)), ("executed_row", np.array([0, 2])),
    ("forecast_tick", np.arange(11, 14)), ("target_xy_px", np.zeros((2, 2))),
    ("executed_visible", np.ones(2)), ("command_pose", np.full((3, 12), np.nan)),
    ("query_xy_px", np.array(["1", "1"], dtype=object)),
])
def test_corrupt_record(field, value):
    r = example()
    r.arrays[field] = value
    with pytest.raises(ValueError):
        validate_record(r)


def test_phase_and_identity():
    r = example()
    r.metadata["forecast_phase"] = "post"
    with pytest.raises(ValueError, match="forecast_tick"):
        validate_record(r)
    r.arrays["forecast_tick"] = r.arrays["forecast_tick"] + 1
    validate_record(r)
    r.metadata["label_target_id"] = "other"
    with pytest.raises(ValueError, match="identity"):
        validate_record(r)


def test_task_and_family_leakage():
    r = example("drawer")
    for regime in ("L", "P", "LP"):
        for split in ("train", "validation"):
            r.metadata["split"] = split
            with pytest.raises(ValueError, match="Held-out task"):
                validate_cohort([r], {"fixture": split}, regime=regime, split=split)
    r.metadata.update(task="lift", split="validation")
    with pytest.raises(ValueError, match="family"):
        validate_cohort([r], {"fixture": "test"}, regime="LP", split="validation")
    with pytest.raises(ValueError, match="Held-out task"):
        validate_cohort([r], {"fixture": "validation"}, regime="P", split="validation")


def test_transactional_consumption(tmp_path):
    l, p = example(), example("push", "second")
    p.metadata["success"] = True
    opts = dict(regime="LP", revision="fixture")
    path, split = tmp_path / "ledger", {"fixture": "train"}
    with pytest.raises(ValueError, match="equal"):
        claim_training_batch(path, [l], split, **opts)
    with pytest.raises(ValueError, match="Stale"):
        claim_training_batch(path, [l, p], split, regime="LP", revision="new")
    l.arrays["executed_visible"][:] = False
    p.arrays["executed_visible"][:] = False
    assert not claim_training_batch(path, [l, p], split, **opts)
    fresh = example(identity="fresh")
    with pytest.raises(ValueError, match="consumed"):
        claim_training_batch(path, [fresh, p], split, **opts)
    assert claim_training_batch(path, [fresh], split, regime="L", revision="fixture")


def test_trajectory_denominators_and_endpoint():
    r = example()
    xy, mask = np.ones((3, 2)), np.array([True, False, True])
    xy[0] = [2, 1]
    score = trajectory_scores(r, xy, mask)
    assert (score["coverage"], score["ade_px"], score["penalized_ade_px"]) == (0.5, 1, 3)
    assert score["endpoint_missing"] and score["fde_px"] is None
    score = trajectory_scores(r, xy, np.zeros(3, bool))
    assert score["coverage"] == 0 and score["ade_px"] is None and score["penalized_ade_px"] == 5
    r.arrays["executed_visible"][:] = False
    score = trajectory_scores(r, xy, mask)
    assert score["empty_visible"] and score["coverage"] is None and score["penalized_ade_px"] is None


def test_paired_outcomes():
    ids = list("abcd")
    base = dict(zip(ids, (True, True, False, False)))
    adapted = dict(zip(ids, (True, False, True, True)))
    assert paired_success(base, adapted) == dict(both_success=1, both_failure=0, rescue=2,
                                                regression=1, starts=4, delta_pp=25)
    with pytest.raises(ValueError, match="start IDs"):
        paired_success(base, {"a": True})


def candidates_fixture():
    candidates = {}
    for step in (4, 1):
        revision = f"weights-{step}"
        observations = []
        for start, task, loss in (("l1", "lift", 0), ("l2", "lift", 2), ("p", "push", 5)):
            record = example(task, f"{step}-{start}")
            record.metadata.update(split="validation", start_id=start, adapter_revision=revision)
            record.arrays["command_pose"] *= step
            observations.append((record, loss))
        candidates[step] = (revision, observations)
    return candidates


def test_source_checkpoint_allocation_and_earliest_tie():
    from nndl_research.data import select_source_checkpoint
    args = dict(regime="LP", allocated_start_ids=["l1", "l2", "p"])
    candidates = candidates_fixture()
    assert select_source_checkpoint(candidates, {"fixture": "validation"}, **args) == (1, 3)
    candidates[1][1].pop()
    with pytest.raises(ValueError, match="every allocated"):
        select_source_checkpoint(candidates, {"fixture": "validation"}, **args)


@pytest.mark.parametrize("corruption,error", [("adapter_revision", "stale"), ("sampling_seed", "context"),
                         ("attempt_id", "Reused"), ("scene_values", "context")])
def test_comparability(corruption, error):
    from nndl_research.data import select_source_checkpoint
    candidates = candidates_fixture()
    record = candidates[1][1][0][0]
    if corruption == "scene_values":
        record.arrays[corruption][:] = 42
    else:
        record.metadata[corruption] = {"adapter_revision": "weights-4", "sampling_seed": 42,
                                       "attempt_id": "4-l1"}[corruption]
    with pytest.raises(ValueError, match=error):
        select_source_checkpoint(candidates, {"fixture": "validation"}, regime="LP",
                                 allocated_start_ids=["l1", "l2", "p"])


def test_legacy_archive_rejected(tmp_path):
    (tmp_path / "summary.json").write_text("{}")
    with pytest.raises(ValueError, match="Legacy episode"):
        load_record(tmp_path)


def test_zero_command_failure_stays_in_allocation(tmp_path):
    r = example()
    for key in ("pre_rgb", "post_rgb", "pre_tick", "post_tick", "executed_row", "target_xyz",
                "target_xy_px", "executed_visible", "contact"):
        r.arrays[key] = r.arrays[key][:0]
    r.metadata.update(termination_reason="policy_timeout", failure_reason="policy_timeout")
    save_record(tmp_path / "zero", r)
    assert not claim_training_batch(tmp_path / "ledger", [load_record(tmp_path / "zero")],
                                    {"fixture": "train"}, regime="L", revision="fixture")
    score = trajectory_scores(r, np.zeros((3, 2)), np.zeros(3, bool))
    assert score["executed_frames"] == 0 and score["endpoint_missing"]


def test_last_native_endpoint_can_be_scored():
    r = example()
    r.metadata["native_horizon"] = 2
    for key in ("forecast_rgb", "forecast_tick", "command_tick", "command_pose", "command_grip"):
        r.arrays[key] = r.arrays[key][:2]
    score = trajectory_scores(r, np.array([[1., 1.], [2., 2.]]), np.ones(2, bool))
    assert not score["endpoint_missing"] and score["fde_px"] == pytest.approx(np.sqrt(2))


@pytest.mark.parametrize("reason", ["policy_timeout", "invalid_command: nonfinite grip at row 2"])
def test_missing_generation_counted(tmp_path, reason):
    from nndl_research.data import failed_generation_record, select_source_checkpoint
    r = example()
    ctx = {k: v for k, v in r.arrays.items() if k.startswith(("history_", "scene_", "sampling_"))
           or k in ("world_to_pixel", "query_xy_px")}
    fail = failed_generation_record(r.metadata, ctx, reason=reason)
    save_record(tmp_path / "failed", fail)
    fail = load_record(tmp_path / "failed", require_replay=True)
    assert fail.arrays["forecast_rgb"].shape == (0, 3, 4, 3)
    assert fail.metadata["failure_reason"] == reason
    assert not claim_training_batch(tmp_path / "ledger", [fail], {"fixture": "train"},
                                    regime="L", revision="fixture")
    scores = trajectory_scores(fail, np.empty((0, 2)), np.empty(0, bool))
    assert scores["native_frames"] == 0 and scores["native_horizon"] == 3 and scores["empty_visible"]
    assert scores["endpoint_missing"]
    assert paired_success({"trial": True}, {"trial": fail.metadata["success"]})["regression"] == 1
    fail.metadata["split"] = "validation"
    r.metadata.update(split="validation", attempt_id="another", adapter_revision="new")
    candidates = {0: ("fixture", [(fail, 0)]), 1: ("new", [(r, 1)])}
    assert select_source_checkpoint(candidates, {"fixture": "validation"}, regime="L",
                                    allocated_start_ids=["trial"]) == (0, 0)


def test_failed_generation_rejects_fabricated_forecast():
    r = example()
    r.metadata["generation_status"] = "failed"
    with pytest.raises(ValueError, match="empty outputs"):
        validate_record(r)


def test_contaminated_source_attempt_rejects_entire_allocation(tmp_path):
    bad = example("push", "contaminated")
    bad.metadata["outcome"] = {"source_training_eligible": False}
    clean = example(identity="clean")
    with pytest.raises(ValueError, match="Ineligible source"):
        claim_training_batch(tmp_path / "claims", [clean, bad], {"fixture": "train"},
                             regime="LP", revision="fixture")
    assert claim_training_batch(tmp_path / "claims", [clean], {"fixture": "train"},
                                regime="L", revision="fixture")
