"""Regression checks for native study preparation and physical outcome controls."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from nndl_research import study_native as sn
from nndl_research.study import QualificationPending


def test_reused_policy_has_distinct_unit_replay_contexts(tmp_path, monkeypatch):
    fields = (
        "checkpoint",
        "vae_weights",
        "sim_config",
        "text_encoder",
        "tracker_checkpoint",
    )
    cfg = dict(tracker_source=str(tmp_path), forecast_phase="pre", overrides=[])
    for key in fields:
        path = tmp_path / key
        path.write_text(key)
        cfg[key] = str(path)
    calls = []

    def load(plan, assets):
        calls.append(plan["regime"])
        return SimpleNamespace(policy=object(), bridge=SimpleNamespace()), {
            "gpu_count": 2
        }

    monkeypatch.setattr(sn, "_RUNTIME_CACHE", {})
    monkeypatch.setattr(sn, "load_placed_runtime", load)
    lift_plan = dict(regime="L", native_backend=cfg, tracker_revision="tracker")
    push_plan = dict(
        lift_plan, regime="P", native_backend=dict(cfg, forecast_phase="post")
    )
    first, execution, _ = sn._placed_models(lift_plan)
    first.bridge.revision = 7
    second, _, _ = sn._placed_models(push_plan)
    assert execution["gpu_count"] == 2 and first.policy is second.policy
    assert first.bridge.regime == "L" and first.bridge.revision == 7
    assert (
        second.bridge.regime == "P"
        and second.bridge.revision == 0
        and second.bridge.expected_phase == "post"
    )
    Path(cfg["vae_weights"]).write_text("changed weights")
    third, _, _ = sn._placed_models(push_plan)
    assert third.policy is not first.policy and calls == ["L", "P"]


def test_pending_source_produces_real_audit_request_before_training(
    tmp_path, monkeypatch
):
    plan = dict(native_backend={"qualification_limits": {}}, regime="L")
    binding = dict(qualification_limits={}, execution={"gpu_count": 2})
    monkeypatch.setattr(sn, "_runtime_plan", lambda *args: (plan, binding, object()))
    seen = []

    def audit(plan, runtime, actual, path, pause):
        assert actual == binding
        seen.append(path)

    monkeypatch.setattr(sn, "_audit_source", audit)
    for seed in (0, 1):
        with pytest.raises(QualificationPending, match="Source frames"):
            sn.prepare_source({}, "L", seed, tmp_path / f"L-{seed}", lambda: None)
    assert seen[0] == seen[1]
    unit = tmp_path / "existing"
    (unit / "source").mkdir(parents=True)
    sn._json(
        unit / "source" / "plan.json",
        {"plan": {"execution_qualification_sha256": "different-gpu"}},
    )
    with pytest.raises(QualificationPending, match="original qualified topology"):
        sn.prepare_source({}, "L", 0, unit, lambda: None)
    assert len(seen) == 2


def test_wrong_evaluation_topology_defers_without_collecting(tmp_path, monkeypatch):
    plan = dict(
        regime="L",
        training_seed=0,
        backbone_id="weights",
        tracker_revision="tracker",
        feature_dim=4,
        batches=[],
        validation=[],
        families={},
    )
    monkeypatch.setattr(
        sn, "_runtime_plan", lambda *args: (plan, {"gpu_count": 2}, object())
    )
    monkeypatch.setattr(sn, "_evidence", lambda *args: {})
    monkeypatch.setattr(
        sn, "NativeStudyEngine", lambda *args: SimpleNamespace(device="cpu")
    )
    adapter = SimpleNamespace(to=lambda *args: SimpleNamespace(eval=lambda: None))
    monkeypatch.setattr(
        sn, "_zero_adapter", lambda *args: SimpleNamespace(eval=lambda: None)
    )
    monkeypatch.setattr(
        sn, "load_adapter", lambda *args, **kw: (adapter, {"revision": 1}, "id")
    )
    monkeypatch.setattr(sn, "target_starts", lambda *args: [])
    sn._json(tmp_path / "paired-execution-binding.json", {"gpu_count": 1})
    with pytest.raises(QualificationPending, match="execution topology"):
        sn.prepare_evaluation(
            {},
            plan,
            {"checkpoint_path": "selected", "adapter_identity": "id"},
            tmp_path,
            lambda: None,
        )


@pytest.mark.parametrize("seed", [0, 1])
def test_separate_drawer_controls_include_real_transient_opening_and_wrong_contact(
    seed,
):
    pytest.importorskip("praxis_sim")
    from nndl_research.environments import TransferEnv

    env = TransferEnv("drawer", seed)
    try:
        for name in (
            "positive",
            "miss",
            "hold",
            "short_pull",
            "reclose",
            "wrong_block",
        ):
            row = sn._drawer_case(env, name)
            assert row["passed"], row
            assert row["outcome"]["success"] == (name == "positive")
            assert np.all(np.diff(np.asarray(env.physics_trace)[:, 0]) > 0)
    finally:
        env.close()


def test_lift_uses_released_hold_and_reports_terminal_diagnostic():
    pytest.importorskip("praxis_sim")
    from nndl_research.environments import TransferEnv

    env = TransferEnv("lift", 0, scene_scheme="source-v1")
    try:
        for pose, grip in env.scripted_chunk():
            env.step(pose, grip)
        result = env.finish()
        assert env.rules.lift_primary == "praxis-pick-color-block"
        assert env.blocks.cfg.lift_height == 0.05 and env.blocks.hold_ticks == 4
        assert (
            result["stock_lift"] is result["success"] is True
            and result["terminal_lift_3cm"]
        )
        assert len(env.physics_trace[0]) == 7 + 3 * len(env.blocks.colours)
    finally:
        env.close()


def test_held_out_continuation_replays_with_physical_timestamps(tmp_path):
    pytest.importorskip("praxis_sim")
    from nndl_research.collection import NativePair, PraxisTile, collect_decision
    from nndl_research.data import save_record
    from nndl_research.environments import TransferEnv
    from nndl_research.scene_replay import replay_saved_scene

    env = TransferEnv("drawer", 0, render=True)
    try:
        tile = PraxisTile(24, 48, 0.01, False)
        obs = env.observe()
        query = (
            tile.transform(obs["exterior"].shape[:2]) @ np.r_[obs["target_xy_px"], 1.0]
        )[:2]
        m = dict(
            attempt_id="test",
            start_id="test",
            family_id="drawer-legacy-0",
            split="test",
            sampling_seed=0,
            native_horizon=21,
            base_checkpoint="fixture",
            adapter_revision="frozen",
            tracker_revision="fixture",
            scene_revision="fixture",
            preprocessing_revision="fixture",
            sampler_settings={"test": True},
            forecast_phase="pre",
            query_method="visible-preaction-center",
        )

        def generate(history):
            poses, grips = zip(*env.scripted_chunk())
            frame = np.concatenate(
                [tile.image(obs["exterior"]), tile.image(obs["wrist"])], axis=1
            )
            return NativePair(
                np.repeat(frame[None], 21, axis=0),
                np.stack(poses),
                np.asarray(grips),
                0,
            )

        record = collect_decision(env, generate, tile, m, query_xy_px=query)
        save_record(tmp_path / "raw", record)
        checked = replay_saved_scene(tmp_path / "raw")
        assert (
            checked.metadata["success"]
            and checked.metadata["scene_status"] == "complete"
        )
        assert checked.arrays["continuation_time_s"][-1] == pytest.approx(0.5)
        assert (
            np.linalg.norm(
                checked.arrays["final_native_target_xyz"]
                - checked.arrays["initial_target_xyz"]
            )
            > 0.05
        )
        assert checked.arrays["physics_trace"].shape[1] == len(
            checked.metadata["physics_trace_columns"]
        )
        assert (
            checked.metadata["outcome_rules"]["drawer_rule"] == "final-hold-inclusive"
        )
    finally:
        env.close()


def test_reviewed_policy_respects_regime_and_reuses_source_captures(tmp_path):
    plan = dict(
        regime="L", batches=[[dict(task="lift", family_id="train")]], validation=[]
    )
    cfg = dict(evidence_dir=str(tmp_path))
    path = tmp_path / "L" / "qualification-policy.json"
    path.parent.mkdir()
    policy = dict(
        regime="L",
        source_starts=[dict(task="lift", family_id="train")],
        qualification_limits={},
    )
    sn._json(path, policy)
    sn._read_source_policy(plan, cfg)
    baseline = dict(
        execution={"gpu_count": 2},
        qualification_policy_sha256=None,
        qualification_limits={},
    )
    reviewed = dict(
        baseline,
        qualification_policy_sha256=cfg["qualification_policy_sha256"],
        qualification_limits={"annotation_agreement": {"threshold": 2.0}},
    )
    assert sn._acquisition(baseline) == sn._acquisition(reviewed)
    assert sn._digest(baseline) != sn._digest(reviewed)
    assert sn._acquisition(baseline) != sn._acquisition(
        dict(baseline, execution={"gpu_count": 1})
    )
    import json

    path.write_text(
        json.dumps(dict(policy, source_starts=[dict(task="push", family_id="target")]))
    )
    with pytest.raises(ValueError, match="another regime"):
        sn._read_source_policy(plan, cfg)


def _machine_fixture(root):
    import json

    task, family = "lift", "lift-source-v1-0"
    start = dict(task=task, family_id=family)
    plan = dict(
        regime="L",
        batches=[[start]],
        families={family: "train"},
        study_mode="autonomous_initial",
    )
    binding = dict(source_audit_per_task=1, forecast_phase="pre", version="fixture")
    root.mkdir(exist_ok=True)
    (root / family).mkdir(exist_ok=True)
    (root / "allocation.json").write_text(json.dumps(dict(allocated=[start])))
    controls = {
        name: dict(image_gradient_l1=[1.0], mean_error_to_translated_target_px=2.0)
        for name in ("disappearance", "translation", "distractor")
    }
    controls.update(
        known_translation_xy_px=[[4.0, 0.0]], native_image_gradient_l1=[1.0]
    )
    row = dict(
        task=task,
        family_id=family,
        scene_replay_exact=True,
        sampling_replay_exact=True,
        source_fixture_clean=True,
        forecast_phase="pre",
        tracker_diagnostics=controls,
        eligible_frames=3,
        adapter_gradient_probe=dict(parameter_gradient_l2=[0.0, 1.0]),
    )
    (root / family / "measurements.json").write_text(json.dumps(row))
    return plan, binding, [row]


def test_machine_verification_uses_source_evidence_and_keeps_human_review_pending(
    tmp_path,
):
    plan, binding, rows = _machine_fixture(tmp_path)
    evidence = sn._machine_verification(plan, binding, tmp_path, rows)
    assert evidence["independent_human_review"] == "pending"
    assert evidence["kind"] == sn.AUTOMATIC_RECEIPT
    assert evidence["receipt_sha256"] == sn.file_sha256(
        tmp_path / "machine-verification.json"
    )
    assert sn._machine_verification(plan, binding, tmp_path, rows) == evidence


@pytest.mark.parametrize(
    "fault", ["fixture", "replay", "task", "adapter", "blank", "translation"]
)
def test_source_machine_verification_fails_closed(tmp_path, fault):
    plan, binding, rows = _machine_fixture(tmp_path)
    row = rows[0]
    if fault == "fixture":
        row["source_fixture_clean"] = False
    elif fault == "replay":
        row["sampling_replay_exact"] = False
    elif fault == "task":
        row["task"] = "drawer"
    elif fault == "adapter":
        row["adapter_gradient_probe"]["parameter_gradient_l2"] = [0.0]
    elif fault == "blank":
        row["tracker_diagnostics"]["disappearance"]["image_gradient_l1"] = [0.0]
    else:
        row["tracker_diagnostics"]["translation"][
            "mean_error_to_translated_target_px"
        ] = 8.0
    with pytest.raises(ValueError):
        sn._machine_verification(plan, binding, tmp_path, rows)
    assert not (tmp_path / "machine-verification.json").exists()


def test_automatic_mode_runs_without_external_evidence(tmp_path, monkeypatch):
    plan, binding, rows = _machine_fixture(tmp_path / "fixture")
    monkeypatch.setattr(sn, "_audit_source", lambda *args: rows)
    monkeypatch.setattr(
        sn, "_machine_verification", lambda *args: {"kind": sn.AUTOMATIC_RECEIPT}
    )
    monkeypatch.setattr(
        sn, "_evidence", lambda *args: pytest.fail("Unexpected external evidence read")
    )
    assert sn._qualify_runtime(plan, binding, None, tmp_path / "L-0", lambda: None) == {
        "kind": sn.AUTOMATIC_RECEIPT
    }


def test_automatic_machine_failure_yields_a_durable_reason(tmp_path, monkeypatch):
    from nndl_research.study import RegimeMachineCheckFailed

    plan, binding, _ = _machine_fixture(tmp_path / "fixture")

    def fail(*args):
        raise ValueError("Exact RGB replay failed")

    monkeypatch.setattr(sn, "_audit_source", fail)
    with pytest.raises(RegimeMachineCheckFailed, match="Exact RGB replay failed"):
        sn._qualify_runtime(plan, binding, None, tmp_path / "L-0", lambda: None)
    (failure,) = tmp_path.glob("source-qualification/*/machine-check-failures/*.json")
    assert sn._read(failure)["failure_type"] == "ValueError"


def test_proxy_retains_unbounded_coordinates_and_physical_outcomes_on_readout_failure():
    import torch
    from nndl_research.data import Record
    from nndl_research.native_backend import _store_tracker_proxy

    class Tracker:
        identity = "test-tracker"

        def __call__(self, observed, imagined, query):
            assert observed.shape == (3, 2, 3) and imagined.shape == (2, 3, 2, 3)
            return torch.tensor([[-1.0, 3.0], [1.0, 0.0]], device=query.device)

    def sample():
        return Record(
            dict(forecast_phase="pre", tracker_revision="test-tracker", success=True),
            dict(
                query_xy_px=np.zeros(2),
                history_exterior_rgb=np.zeros((1, 2, 3, 3), np.uint8),
                forecast_rgb=np.zeros((2, 2, 3, 3), np.uint8),
            ),
        )

    record = _store_tracker_proxy(sample(), Tracker(), device="cpu")
    assert (
        record.metadata["tracker_proxy"]["validation"]
        == "independent-human-review-pending"
    )
    assert record.arrays["tracker_proxy_xy_px"].tolist() == [[-1.0, 3.0], [1.0, 0.0]]
    tracker = Tracker()
    tracker.identity = "unexpected"
    missing = _store_tracker_proxy(sample(), tracker, device="cpu")
    assert missing.metadata["success"] and "tracker_proxy_xy_px" not in missing.arrays
    assert (
        "Tracker identity differs"
        in missing.metadata["tracker_proxy_unavailable_reason"]
    )
    failed = sample()
    failed.metadata["success"] = False
    failed.arrays["forecast_rgb"] = failed.arrays["forecast_rgb"][:0]
    assert _store_tracker_proxy(failed, Tracker(), device="cpu").arrays[
        "tracker_proxy_xy_px"
    ].shape == (0, 2)


def test_native_replay_binds_unreviewed_proxy_and_exact_machine_receipt():
    from nndl_research.data import Record

    engine = object.__new__(sn.NativeStudyEngine)
    engine.plan = {"study_mode": sn.AUTOMATIC_STUDY}
    engine.evidence = {
        "kind": sn.AUTOMATIC_RECEIPT,
        "receipt_sha256": "exact-source-fingerprint",
    }
    engine.runtime = SimpleNamespace(bridge=lambda record, adapter: "verified replay")
    record = Record(
        dict(
            study_mode=sn.AUTOMATIC_STUDY,
            qualification_evidence=engine.evidence,
            tracker_proxy_validity="independent-human-review-pending",
        ),
        {},
    )
    assert engine.replay(record, None) == "verified replay"
    record.metadata["qualification_evidence"] = {
        "kind": sn.AUTOMATIC_RECEIPT,
        "receipt_sha256": "other-topology",
    }
    with pytest.raises(ValueError, match="same source machine receipt"):
        engine.replay(record, None)
