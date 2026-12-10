"""Exercise real source updates, independent claims and frozen test scheduling on CPU."""
from collections import Counter
from copy import deepcopy
import json
import importlib.util
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import pytest

from nndl_research.correction import load_adapter

from nndl_research import study
from nndl_research.experiment import SyntheticBackend


def config(mode="independently_reviewed"):
    path = Path(__file__).resolve().parents[1] / "configs" / "study.json"
    result = json.loads(path.read_text())
    result["protocol"].update(train_attempts=2, validate_after=[0, 1], validation_per_task=1,
                              test_per_task=1, width=3)
    result["study_mode"] = mode
    result["protocol_status"] = "locked"
    return result


class ArithmeticIntegration:
    def __init__(self):
        self.sources = []
        self.targets = []

    def prepare_source(self, cfg, regime, seed, unit, pause):
        plan = study.source_plan(cfg, regime, seed)
        plan.update(feature_dim=4, backbone_id="fixture", source_id=SyntheticBackend.source_id,
                    tracker_revision="fixture-readout")
        self.sources.append(unit.name)
        return plan, SyntheticBackend(plan)

    def prepare_evaluation(self, cfg, plan, selection, unit, pause):
        assert (unit.parent / "test-lock.json").is_file()
        assert len(list(unit.parent.glob("*/selected.json"))) == 9
        assert Path(selection["checkpoint_path"]).is_file()
        self.targets.append(unit.name)
        return study.target_starts(cfg), Mock(), None


def evaluate(output, starts, *, model_id, training_seed, capture, readout, bootstrap_seed, motion_cutpoints_cm, pause):
    pause()
    report = dict(starts=starts, tasks={s["task"]: dict(delta_pp=0, paired_penalized_ade_delta_px={"estimate": 0})
                                        for s in starts}, model_id=model_id, training_seed=training_seed,
                  forecast_readout_pending=False, capture_complete=True)
    output.mkdir(exist_ok=True)
    (output / "evaluation.json").write_text(json.dumps(report))
    return report


def test_equal_exposure_and_disjoint_allocations():
    cfg = config()
    cfg["protocol"]["train_attempts"] = 12
    joint = study.source_plan(cfg, "LP", 0)
    lift = study.source_plan(cfg, "L", 0)
    push = study.source_plan(cfg, "P", 2)
    assert joint["families"] == lift["families"] == push["families"]
    assert joint["batches"] == study.source_plan(cfg, "LP", 1)["batches"]
    assert joint["train_attempts"] == lift["train_attempts"] == push["train_attempts"] == 12
    assert Counter(s["task"] for b in joint["batches"] for s in b) == {"lift": 6, "push": 6}
    assert set(joint["families"][s["family_id"]] for s in study.target_starts(cfg)) == {"test"}
    cfg["protocol"]["test_seed_start"] = cfg["protocol"]["validation_seed_start"]
    with pytest.raises(ValueError, match="overlap"):
        study.source_plan(cfg, "L", 0)


def test_another_worker_claim_and_global_freeze(tmp_path):
    native, cfg = ArithmeticIntegration(), config()
    code = """from pathlib import Path
import fcntl, sys
path = Path(sys.argv[1])
path.parent.mkdir()
with path.open("a") as f:
    fcntl.flock(f, fcntl.LOCK_EX)
    print("claimed", flush=True)
    sys.stdin.readline()
"""
    with subprocess.Popen([sys.executable, "-c", code, str(tmp_path / "L-seed-0/claim.lock")],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as worker:
        assert worker.stdout.readline().strip() == "claimed"
        partial = study.run_study(cfg, tmp_path, native=native, evaluator=evaluate)
        assert partial["active_elsewhere"] == ["L-seed-0"]
        assert len(native.sources) == 8
        assert native.targets == []
        assert not (tmp_path / "test-lock.json").exists()
        worker.communicate("\n", timeout=10)
    result = study.run_study(cfg, tmp_path, native=native, evaluator=evaluate)
    assert result["stage"] == "complete"
    assert len(set(native.sources)) == len(set(native.targets)) == len(result["evaluations"]) == 9
    assert study.run_study(cfg, tmp_path, native=native, evaluator=evaluate) == result
    assert len(native.sources) == len(native.targets) == 9
    curve = json.loads((tmp_path / "LP-seed-0/source/source-validation.json").read_text())
    assert [r["train_attempts"] for r in curve] == [0, 2]
    assert all(row["tasks"]["lift"]["attempts"] == row["tasks"]["push"]["attempts"] == 1 for row in curve)
    state = json.loads((tmp_path / "LP-seed-0/source/publications/000001/state.json").read_text())
    assert max(state["adapter_gradient_l2"].values()) > 0 and state["adapter_max_abs_change"] > 0
    assert len(set(state["attempts"])) == 2
    different = deepcopy(cfg)
    different["protocol"]["test_per_task"] += 1
    with pytest.raises(ValueError, match="metadata differs"):
        study.run_study(different, tmp_path, native=native, evaluator=evaluate)


def test_evidence_required_and_durable_pause(tmp_path):
    native, cfg = ArithmeticIntegration(), config()
    cfg["protocol_status"] = "source_development"
    pending = study.run_study(cfg, tmp_path, native=native, evaluator=evaluate)
    assert len(pending["pending"]) == 9
    assert not list(tmp_path.glob("*/source/selection.json"))
    cfg["protocol_status"] = "locked"
    def stop():
        first = tmp_path / "L-seed-0/source/validation/000000/0"
        if (first / "loss.json").exists():
            raise study.StudyPause("deadline")
    with pytest.raises(study.StudyPause):
        study.run_study(cfg, tmp_path, native=native, evaluator=evaluate, pause=stop)
    assert not (tmp_path / "L-seed-0/source/train/000001/0/ticket.json").exists()
    result = study.run_study(cfg, tmp_path, native=native, evaluator=evaluate)
    assert result["stage"] == "complete"


def test_target_schedule_mutation_and_missing_qualification(tmp_path):
    native, cfg = ArithmeticIntegration(), config()
    prepare = native.prepare_source
    def missing(config, regime, seed, unit, pause):
        if regime == "LP":
            raise study.QualificationPending("Tracker annotation is pending")
        return prepare(config, regime, seed, unit, pause)
    native.prepare_source = missing
    status = study.run_study(cfg, tmp_path, native=native, evaluator=evaluate)
    assert set(status["pending"]) == {f"LP-seed-{i}" for i in range(3)}
    assert native.targets == []
    native.prepare_source = prepare
    def wrong(config, plan, selection, unit, pause):
        starts = study.target_starts(config)
        starts[0]["scene_seed"] += 1
        return starts, None, None
    native.prepare_evaluation = wrong
    with pytest.raises(ValueError, match="frozen evaluation schedule"):
        study.run_study(cfg, tmp_path, native=native, evaluator=evaluate)
    assert not list(tmp_path.glob("*/evaluated.json"))


def test_real_evaluation_and_independent_readout_resume(tmp_path):
    import hashlib
    cfg = config()
    native = ArithmeticIntegration()
    review = tmp_path / "independent-readout"
    review.mkdir()
    cfg["native_backend"]["evaluation_readout"] = str(review)
    root = tmp_path / "work"
    captured = []

    def evaluation_context(config, plan, selected, unit, pause):
        backend = SyntheticBackend(plan)
        model, meta, _ = load_adapter(Path(selected["checkpoint_path"]), backbone_id=plan["backbone_id"],
                                      regime=plan["regime"])
        frozen, _, _ = load_adapter(unit / "source/publications/000000/adapter.pt",
                                    backbone_id=plan["backbone_id"], regime=plan["regime"])

        def capture(start, arm, attempt):
            model_id = "frozen" if arm == "frozen" else selected["adapter_identity"]
            record = backend.collect(start, attempt, frozen if arm == "frozen" else model,
                                     0 if arm == "frozen" else meta["revision"], model_id, "test")
            record.metadata.update(outcome_rules={"fixture": "failed outcome"},
                                   outcome={"success": False})
            captured.append(attempt)
            return record

        return study.target_starts(config), capture, None

    native.prepare_evaluation = evaluation_context
    status = study.run_study(cfg, root, native=native)
    assert status["stage"] == "evaluation" and len(status["pending"]) == 9
    assert len(captured) == len(set(captured)) == 54
    assert len(list(root.glob("*/captures-complete.json"))) == 9
    assert not (root / "complete.json").exists()
    protocol = review / "protocol.txt"
    protocol.write_text("Arithmetic fixture: score every marked coordinate.\n")
    (review / "manifest.json").write_text(json.dumps(
        dict(kind="independent_human", blinded=True, protocol_file=protocol.name,
             protocol_sha256=hashlib.sha256(protocol.read_bytes()).hexdigest())))
    (review / "second-reader").mkdir()
    for path in root.glob("*/evaluation/blinded-readout/*/form.json"):
        form = json.loads(path.read_text())
        form["reader"] = "arithmetic test fixture"
        for row in form["frames"]:
            row.update(imagined_status="correct", imagined_xy_px=[2., 2.],
                       executed_visible=True, executed_xy_px=[2., 2.])
        (review / f"{path.parent.name}.json").write_text(json.dumps(form))
        (review / "second-reader" / f"{path.parent.name}.json").write_text(
            json.dumps(dict(form, reader="distinct arithmetic fixture")))
    native.prepare_evaluation = Mock(side_effect=AssertionError("CPU scoring must reuse captured pairs"))
    awaiting = study.run_study(cfg, root, native=native)
    assert len(awaiting["pending"]) == 9
    assert not (root / "complete.json").exists()
    for report_path in root.glob("*/evaluation/evaluation.json"):
        report = json.loads(report_path.read_text())
        scope = report["readout_qualification"]["scope"]
        assert scope["registry_sha256"] == report["registry_sha256"]
        (review / f"{scope['registry_sha256']}.qualification.json").write_text(json.dumps(
            dict(scope=scope, decision="accepted", reviewer="external arithmetic fixture",
                 evidence_file=protocol.name, evidence_sha256=hashlib.sha256(protocol.read_bytes()).hexdigest())))
    complete = study.run_study(cfg, root, native=native)
    assert complete["stage"] == "complete"
    assert len(captured) == 54
    for regime in study.REGIMES:
        assert complete["across_training_seeds"][regime]["drawer"]["delta_pp"]["fitted_runs"] == 3


def test_worker_reclaims_a_peer_unit_after_finishing_available_fits(tmp_path):
    native, cfg = ArithmeticIntegration(), config()
    lock = study._claim(tmp_path / "L-seed-0/claim.lock")
    assert lock.__enter__()

    def release():
        assert len(native.sources) == 8 and not native.targets
        lock.__exit__(None, None, None)

    wait = Mock(side_effect=release)
    result = study.run_study(cfg, tmp_path, native=native, evaluator=evaluate, wait_for_peer=wait)
    assert result["stage"] == "complete"
    wait.assert_called_once()
    assert native.sources[-1] == "L-seed-0" and len(native.targets) == 9


def test_worker_checks_deadline_while_waiting_for_a_peer(tmp_path):
    native, cfg = ArithmeticIntegration(), config()
    cfg["protocol_status"] = "source_development"
    expired = []
    def pause():
        if expired:
            raise study.StudyPause("deadline")

    with study._claim(tmp_path / "L-seed-0/claim.lock") as held:
        assert held
        with pytest.raises(study.StudyPause, match="deadline"):
            study.run_study(cfg, tmp_path, native=native, evaluator=evaluate, pause=pause,
                            wait_for_peer=lambda: expired.append(True))
    assert len(native.sources) == 8
    assert not (tmp_path / "test-lock.json").exists()


def test_uncertain_source_attempt_replacement_and_exposure(tmp_path):
    from nndl_research.experiment import run_experiment
    native = ArithmeticIntegration()
    plan, backend = native.prepare_source(config(), "L", 0, tmp_path, lambda: None)
    collect = backend.collect
    abandoned = []
    def stop(start, attempt, adapter, revision, identity, split):
        if split == "train" and not abandoned:
            abandoned.append(attempt)
            raise InterruptedError("power failure before durable raw record")
        return collect(start, attempt, adapter, revision, identity, split)
    backend.collect = stop
    backend.recover = lambda *args: None
    with pytest.raises(InterruptedError):
        run_experiment(plan, tmp_path, backend)
    result = run_experiment(plan, tmp_path, backend)
    train = result["source_exposure"]["train"]
    assert train["attempt_count_bounds"] == [2, 3]
    assert train["unconfirmed_attempts"][0]["attempt_id"] == abandoned[0]
    assert train["unconfirmed_attempts"][0]["physical_execution"] == "unknown"
    assert result == run_experiment(plan, tmp_path, backend)


@pytest.mark.parametrize("failure", [False, True])
def test_validation_rejects_unsupervised_candidate(tmp_path, failure):
    from nndl_research.data.records import failed_generation_record
    from nndl_research.experiment import run_experiment
    native = ArithmeticIntegration()
    plan, backend = native.prepare_source(config(), "L", 0, tmp_path, lambda: None)
    collect = backend.collect
    def invalid(start, attempt, adapter, revision, identity, split):
        record = collect(start, attempt, adapter, revision, identity, split)
        if split == "validation" and revision == 1:
            if failure:
                context = {k: v for k, v in record.arrays.items() if k.startswith(("scene_", "history_", "sampling_"))
                           or k in ("query_xy_px", "world_to_pixel")}
                return failed_generation_record(record.metadata, context, reason="injected sampler failure")
            record.arrays["executed_visible"][:] = False
        return record
    backend.collect = invalid
    result = run_experiment(plan, tmp_path, backend)
    assert result["boundary"] == 0
    curve = json.loads((tmp_path / "source-validation.json").read_text())
    assert curve[1]["tasks"]["lift"]["failed_generations"] == int(failure)
    assert curve[1]["source_validation_loss"] is None and not curve[1]["eligible"]


def _allocation_driver():
    path = Path(__file__).resolve().parents[1] / "scripts/run_study.py"
    spec = importlib.util.spec_from_file_location("study_allocation_cli", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.run_allocation


def test_evidence_wait_uses_metadata_until_review_arrives(tmp_path):
    run_allocation = _allocation_driver()
    cfg = config()
    evidence = tmp_path / "review"
    evidence.mkdir()
    cfg["native_backend"].update(evidence_dir=str(evidence), evaluation_readout=str(tmp_path / "reader"))
    worker = Mock(side_effect=[dict(stage="source"), dict(stage="complete")])
    def provide(_seconds):
        (evidence / "source-limits.json").write_text("{}")
    assert run_allocation(cfg, tmp_path, lambda: None, wait_for_evidence=True, sleep=provide,
                          worker=worker)["stage"] == "complete"
    assert worker.call_count == 2


def test_new_review_interrupts_peer_wait(tmp_path):
    run_allocation = _allocation_driver()
    cfg = config()
    cfg["native_backend"].update(evidence_dir=str(tmp_path), evaluation_readout=str(tmp_path / "reader"))
    path = tmp_path / "qualification-policy.json"
    def held(config, root, *, pause, wait_for_peer):
        if not path.exists():
            wait_for_peer()
            pytest.fail("The worker must revisit newly eligible source fits")
        return {"stage": "complete"}
    assert run_allocation(cfg, tmp_path, lambda: None, wait_for_evidence=True,
                          sleep=lambda _: path.write_text("{}"), worker=held)["stage"] == "complete"


class AutonomousIntegration(ArithmeticIntegration):
    def __init__(self, *, failing_regime=None, retire=None):
        super().__init__()
        self.failing_regime = failing_regime
        self.retire = retire
        self.captures = []

    def prepare_source(self, cfg, regime, seed, unit, pause):
        freeze = json.loads((unit.parent / "protocol-lock.json").read_text())
        assert len(freeze["source_plan_sha256"]) == 9
        assert freeze["families"] == study.source_plan(cfg, regime, seed)["families"]
        if regime == self.failing_regime:
            self.sources.append(unit.name)
            raise study.RegimeMachineCheckFailed("Measured native capture and replay disagree")
        return super().prepare_source(cfg, regime, seed, unit, pause)

    def prepare_evaluation(self, cfg, plan, selection, unit, pause):
        from nndl_research.evaluation import UnrecoverablePair
        backend = SyntheticBackend(plan)
        self.targets.append(unit.name)
        frozen, _, _ = load_adapter(unit / "source/publications/000000/adapter.pt",
                                    backbone_id=plan["backbone_id"], regime=plan["regime"])
        adapted, meta, _ = load_adapter(Path(selection["checkpoint_path"]),
                                        backbone_id=plan["backbone_id"], regime=plan["regime"])
        receipt = json.loads((unit / "test-lock.json").read_text())
        assert receipt["selection"]["checkpoint_sha256"] == selection["checkpoint_sha256"]
        def capture(start, arm, attempt):
            self.captures.append((unit.name, start["start_id"], arm, attempt))
            if (unit.name, start["task"]) == self.retire:
                raise UnrecoverablePair("Arithmetic fixture permanently lost the reset")
            model_id = "frozen" if arm == "frozen" else selection["adapter_identity"]
            record = backend.collect(start, attempt, frozen if arm == "frozen" else adapted,
                                     0 if arm == "frozen" else meta["revision"], model_id, "test")
            record.metadata.update(outcome_rules={"fixture": "own commands"}, outcome={"success": False},
                                   tracker_proxy=dict(method="frozen-cotracker-point-v1",
                                       validation="independent-human-review-pending",
                                       tracker_revision=plan["tracker_revision"], phase=record.metadata["forecast_phase"]))
            record.arrays["tracker_proxy_xy_px"] = record.arrays["target_xy_px"].copy() + 0.25
            return record
        return study.target_starts(cfg), capture, None


def test_autonomous_no_human_first_pair_pause_resume_and_full_study(tmp_path):
    cfg = config("autonomous_initial")
    native = AutonomousIntegration()
    def stop_after_first_pair():
        path = tmp_path / "L-seed-0/machine-coverage.json"
        if path.exists() and json.loads(path.read_text())["tasks"]["lift"]["complete_pairs"]:
            raise study.StudyPause("allocation deadline after first pair")
    with pytest.raises(study.StudyPause):
        study.run_study(cfg, tmp_path, native=native, pause=stop_after_first_pair)
    assert native.sources == native.targets == ["L-seed-0"]
    assert len(native.captures) == 2
    report = json.loads((tmp_path / "progress.json").read_text())
    assert report["published_fits"] == 0
    assert report["tasks"]["lift"]["complete_pairs"] == 1
    assert report["tasks"]["lift"]["pending_pairs"] == 8 and report["tasks"]["lift"]["full_delta_pp"] is None
    assert report["tasks"]["push"]["observed_delta_pp"] is None
    changed = deepcopy(cfg)
    changed["protocol"]["optimizer"]["lr"] *= 2
    with pytest.raises(ValueError, match="metadata differs"):
        study.run_study(changed, tmp_path, native=native)
    result = study.run_study(cfg, tmp_path, native=native)
    assert result["stage"] == "complete" and result["physical_results_complete"]
    assert len(native.captures) == len(set(a[:3] for a in native.captures)) == 54
    assert native.sources[:3] == ["L-seed-0", "P-seed-0", "LP-seed-0"]
    assert len(result["evaluations"]) == len(list(tmp_path.glob("*/evaluated.json"))) == 9
    assert not (tmp_path / "independent-readout").exists()
    assert not (tmp_path / "test-lock.json").exists()
    perfit = json.loads((tmp_path / "L-seed-0/evaluation/physical-results.json").read_text())
    assert perfit["independent_forecast_review_pending"] and perfit["forecast_proxy_available"]
    assert perfit["readout_qualification"]["status"] == "awaiting_external_review"
    assert result["across_training_seeds"]["LP"]["drawer"]["tracking_proxy_ade_delta_px"]["fitted_runs"] == 3
    assert study.run_study(cfg, tmp_path, native=native) == result
    assert len(native.captures) == 54


def test_autonomous_machine_failure_keeps_other_fits_and_releases_allocation(tmp_path):
    cfg = config("autonomous_initial")
    native = AutonomousIntegration(failing_regime="L")
    def worker(cfg, root, pause, wait_for_peer):
        return study.run_study(cfg, root, pause=pause, native=native, wait_for_peer=wait_for_peer)
    wait = Mock(side_effect=AssertionError("Human evidence polling is outside the autonomous study"))
    result = _allocation_driver()(cfg, tmp_path, lambda: None, wait_for_evidence=False, sleep=wait, worker=worker)
    assert result["stage"] == "partial" and result["published_fits"] == 6
    assert set(result["machine_failures"]) == {f"L-seed-{i}" for i in range(3)}
    assert len(native.sources) == 7 and len(native.targets) == 6
    assert not (tmp_path / "complete.json").exists()
    wait.assert_not_called()


def test_autonomous_terminal_missing_keeps_observed_and_designated_counts(tmp_path):
    cfg = config("autonomous_initial")
    native = AutonomousIntegration(retire=("L-seed-0", "drawer"))
    result = study.run_study(cfg, tmp_path, native=native)
    assert result["stage"] == "terminal_partial" and not result["physical_results_complete"]
    assert (tmp_path / "terminal-partial.json").is_file() and not (tmp_path / "complete.json").exists()
    drawer = json.loads((tmp_path / "progress.json").read_text())["tasks"]["drawer"]
    assert drawer["complete_pairs"] == 8 and drawer["infrastructure_missing"] == 1
    assert drawer["pending_pairs"] == 0 and drawer["full_delta_pp"] is None
    assert drawer["paired_outcomes"]["both_failure"] == 8 and drawer["observed_delta_pp"] == 0


def test_autonomous_waits_only_for_shared_prerequisite_of_available_fits(tmp_path):
    native, cfg = AutonomousIntegration(), config("autonomous_initial")
    ready = []
    prepare = native.prepare_source
    def shared(config, regime, seed, unit, pause):
        if regime == "L" and not ready:
            raise study.SharedSourceAuditBusy("Peer is measuring the same source audit")
        return prepare(config, regime, seed, unit, pause)
    native.prepare_source = shared
    def unlock():
        assert len(native.targets) == 6
        ready.append(True)
    result = study.run_study(cfg, tmp_path, native=native, wait_for_peer=unlock)
    assert result["stage"] == "complete" and ready == [True]


def test_autonomous_exits_when_a_peer_owns_the_last_fit(tmp_path):
    native, cfg = AutonomousIntegration(), config("autonomous_initial")
    wait = Mock(side_effect=AssertionError("The peer owns both fitting and evaluation"))
    with study._claim(tmp_path / "L-seed-0/claim.lock"):
        result = study.run_study(cfg, tmp_path, native=native, wait_for_peer=wait)
    assert result["active_elsewhere"] == ["L-seed-0"] and result["published_fits"] == 8
    wait.assert_not_called()


def test_context_stratification_preserves_completed_physical_study(tmp_path):
    class DifferentRender(AutonomousIntegration):
        def prepare_evaluation(self, cfg, plan, selection, unit, pause):
            starts, capture, readout = super().prepare_evaluation(cfg, plan, selection, unit, pause)
            def rendered(start, arm, attempt):
                record = capture(start, arm, attempt)
                if plan["training_seed"] == 2:
                    # A different renderer produces a one-code RGB difference in the reset.
                    for key in ("history_exterior_rgb", "pre_rgb"):
                        record.arrays[key][0, 0, 0, 0] ^= 1
                return record
            return starts, rendered, readout
    result = study.run_study(config("autonomous_initial"), tmp_path, native=DifferentRender())
    assert result["stage"] == "complete" and result["physical_results_complete"]
    assert len(result["evaluations"]) == 9
    assert all(row["physical_results_complete"] for row in result["evaluations"].values())
    for regime in study.REGIMES:
        for task in study.TASKS:
            summary = result["across_training_seeds"][regime][task]
            assert summary["delta_pp"]["run_mean"] is None
            assert summary["delta_pp"]["between_training_seed_sd"] is None
            assert summary["delta_pp"]["per_seed"] == {"0": 0, "1": 0, "2": 0}
            strata = summary["context_aggregation"]
            assert strata["status"] == "stratified"
            assert sorted(group["training_seeds"] for group in strata["strata"]) == [[0, 1], [2]]
            assert all(group["metrics"]["delta_pp"]["run_mean"] == 0 for group in strata["strata"])
