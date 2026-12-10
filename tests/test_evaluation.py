import json

import numpy as np
import pytest

from nndl_research import evaluation as ev
from nndl_research.data import failed_generation_record
from test_data import example


def start(i):
    return dict(
        start_id=f"s{i}",
        family_id=f"family-{i}",
        task="lift",
        scene_seed=i,
        sampling_seed=100 + i,
        query_xy_px=[1.0, 1.0],
    )


def capture(s, arm, attempt):
    r = example("lift", s["start_id"])
    success = (s["scene_seed"] == 0) == (arm == "adapted")
    m, a = r.metadata, r.arrays
    m.update(
        attempt_id=attempt,
        adapter_revision="frozen" if arm == "frozen" else "fit-A",
        split="test",
        family_id=s["family_id"],
        sampling_seed=s["sampling_seed"],
        scene_snapshot={"seed": s["scene_seed"]},
        outcome_rules={"lift_height": 0.03},
        success=success,
        outcome={
            "success": success,
            "lift_m": 0.04 if success else 0,
            "task_shortfall_m": 0 if success else 0.03,
        },
    )
    for key in ("post_rgb", "pre_rgb", "target_xyz", "target_xy_px", "contact", "executed_visible"):
        a[key] = np.concatenate([a[key], a[key][-1:]])
    a["executed_row"] = np.arange(3)
    a["pre_tick"], a["post_tick"] = np.arange(10, 13), np.arange(11, 14)
    a["initial_target_xyz"], a["final_native_target_xyz"] = (
        np.array([0.0, 0.0, 0.0]),
        np.array([0.02, 0.0, 0.0]),
    )
    return r


def readout(record):
    return {
        "binding": ev._annotation_binding(record),
        "reader": "blinded reader A",
        "frames": [
            dict(
                tick=int(t),
                imagined_status="correct",
                imagined_xy_px=[1.0, 1.0],
                executed_visible=True,
                executed_xy_px=[1.0, 1.0],
            )
            for t in record.arrays["forecast_tick"]
        ],
    }


def test_annotation_penalty_and_endpoint():
    r = capture(start(1), "adapted", "123")
    labels = readout(r)
    rows = labels["frames"]
    rows[0]["imagined_xy_px"] = [2, 1]
    rows[1].update(imagined_status="wrong_identity", imagined_xy_px=None)
    rows[2].update(imagined_status="missing", imagined_xy_px=None)
    score, _ = ev._score_annotation(r, labels)
    assert score["ade_px"] == 1 and score["penalized_ade_px"] == pytest.approx(11 / 3)
    assert score["wrong_identity"] == score["missing"] == 1
    assert score["coverage"] == pytest.approx(1 / 3) and score["fde_px"] is None
    r.arrays["executed_visible"][:] = False
    score, _ = ev._score_annotation(r, labels)
    assert score["empty_visible"] and score["penalized_ade_px"] is score["coverage"] is None
    labels["binding"]["phase"] = "post"
    with pytest.raises(ValueError, match="Annotation differs"):
        ev._score_annotation(r, labels)


def test_pair_resume_all_starts_and_blinded_cpu_readout(tmp_path):
    starts = [start(i) for i in range(2)]
    calls = []

    def interrupted(s, arm, attempt):
        calls.append((s["start_id"], arm))
        if len(calls) == 2:
            raise RuntimeError("lost allocation")
        return capture(s, arm, attempt)

    run = tmp_path / "run"
    options = dict(training_seed=8, model_id="fit-A", bootstrap_seed=41)
    with pytest.raises(RuntimeError, match="lost allocation"):
        ev.run_paired_evaluation(run, starts, capture=interrupted, **options)
    assert len(list((run / "interrupted").glob("*/frozen/arrays.npz"))) == 1
    assert not (run / "capture-complete.json").exists()
    r = ev.run_paired_evaluation(run, starts, capture=interrupted, **options)
    assert calls[:4] == [("s0", "frozen"), ("s0", "adapted")] * 2
    t = r["tasks"]["lift"]
    assert (t["paired_outcomes"]["rescue"], t["paired_outcomes"]["regression"], t["delta_pp"]) == (1, 1, 0)
    assert t["observed_success_delta_pp"]["valid_resamples"] == 10000 and r["forecast_readout_pending"]
    assert t["full_population_penalized_delta_bounds_px"] == [-5, 5]
    annotations = tmp_path / "labels"
    annotations.mkdir()
    (annotations / "rules.txt").write_text(
        "Independently mark the center of the named object on each image."
    )
    (annotations / "manifest.json").write_text(
        json.dumps(
            dict(
                kind="independent_human",
                blinded=True,
                protocol_file="rules.txt",
                protocol_sha256=ev._sha(annotations / "rules.txt"),
            )
        )
    )
    for slot in (run / "pairs").iterdir():
        for arm in ev.ARMS:
            trial = ev.load_record(slot / arm)
            labels = readout(trial)
            if arm == "adapted":
                labels["frames"][-1].update(imagined_status="wrong_identity", imagined_xy_px=None)
            name = trial.metadata["attempt_id"]
            assert (run / "blinded-readout" / name / "form.json").exists()
            (annotations / f"{name}.json").write_text(json.dumps(labels))
    scored = ev.run_paired_evaluation(run, starts, readout=annotations, **options)
    t = scored["tasks"]["lift"]
    assert not scored["forecast_readout_pending"] and t["paired_forecast_excluded"] == 0
    assert t["paired_penalized_ade_delta_px"]["estimate"] == pytest.approx(5 / 3)
    assert t["common_visible_penalized_delta_px"]["estimate"] == pytest.approx(5 / 3)
    assert scored["media"]["by_task"]["lift"]["regression"]["start_id"] == "s1"
    review = scored["readout_qualification"]
    assert review["status"] == "awaiting_external_review"
    second = annotations / "second-reader"
    second.mkdir()
    name = scored["starts"][0]["arms"]["frozen"]["attempt_id"] + ".json"
    labels = json.loads((annotations / name).read_text())
    labels["reader"] = "blinded reader B"
    (second / name).write_text(json.dumps(labels))
    scored = ev.run_paired_evaluation(run, starts, readout=annotations, **options)
    review = scored["readout_qualification"]
    assert review["blinded_second_reader_arms"] == 1
    assert scored["starts"][0]["arms"]["frozen"]["forecast"]["second_reader"]["status_agreement"] == 1
    (annotations / "review.txt").write_text("The blinded readers agree on the reviewed material.")
    signoff = dict(
        scope=review["scope"],
        reviewer="external reviewer",
        decision="accepted",
        evidence_file="review.txt",
        evidence_sha256=ev._sha(annotations / "review.txt"),
    )
    (annotations / (scored["registry_sha256"] + ".qualification.json")).write_text(json.dumps(signoff))
    accepted = ev.run_paired_evaluation(run, starts, readout=annotations, **options)
    assert accepted["readout_qualification"]["status"] == "externally_accepted"
    (annotations / "review.txt").write_text("Changed review content")
    with pytest.raises(ValueError, match="evidence changed"):
        ev.run_paired_evaluation(run, starts, readout=annotations, **options)
    with pytest.raises(ValueError, match="Changed locked"):
        ev.run_paired_evaluation(run, list(reversed(starts)), readout=annotations, **options)


def test_policy_failure_and_infrastructure_bounds(tmp_path):
    def interrupted(s, arm, attempt):
        if s["start_id"] == "s1":
            raise ev.UnrecoverablePair("Fixture restoration failed on repeated infrastructure retries")
        r = capture(s, arm, attempt)
        if arm == "frozen":
            base = {
                k: v
                for k, v in r.arrays.items()
                if k.startswith(("scene_", "sampling_", "history_"))
                or k in ("query_xy_px", "world_to_pixel")
            }
            return failed_generation_record(r.metadata, base, reason="invalid wire commands")
        return r

    r = ev.run_paired_evaluation(
        tmp_path, [start(0), start(1)], training_seed=1, model_id="fit-A", capture=interrupted
    )
    task = r["tasks"]["lift"]
    assert task["paired_outcomes"]["rescue"] == 1 and task["delta_pp"] is None
    assert task["full_population_success_delta_bounds_pp"] == [0, 100]
    assert task["arms"]["frozen"]["empty_executed_visible_rate"] == 1.0
    assert task["paired_forecast_excluded"] == 2


def test_reject_changed_pair_context(tmp_path):
    def mismatch(s, arm, attempt):
        r = capture(s, arm, attempt)
        if arm == "adapted":
            r.arrays["history_pose"] *= 2
        return r

    with pytest.raises(ValueError, match="Mismatched paired"):
        ev.run_paired_evaluation(tmp_path, [start(0)], training_seed=1, model_id="fit-A", capture=mismatch)
    assert not list((tmp_path / "pairs").iterdir())


def test_family_bootstrap_and_training_seed_sd():
    a = ev._bootstrap([100.0, 100.0, -100.0], ["A", "A", "B"], 5)
    assert a["estimate"] == pytest.approx(100 / 3) and a["families"] == 2
    assert a["interval_95"] == [-100, 100]
    assert ev._bootstrap([100.0, -100.0], ["A", "A"], 5)["interval_95"] is None

    def report(seed, delta):
        return dict(
            training_seed=seed,
            starts=[start(0)],
            tasks=dict(lift=dict(delta_pp=delta, paired_penalized_ade_delta_px=dict(estimate=None))),
        )

    out = ev.summarize_training_seeds([report(1, 0), report(2, 10), report(3, 20)])
    assert out["lift"]["delta_pp"]["between_training_seed_sd"] == 10
    assert out["lift"]["paired_penalized_ade_delta_px"]["fitted_runs"] == 0


def test_one_sided_support_and_common_frame_bounds():
    records = {arm: capture(start(0), arm, arm) for arm in ev.ARMS}
    row = ev._score_pair(start(0), records, None, "media")
    for arm, record in records.items():
        row["arms"][arm]["forecast"] = ev._score_annotation(record, readout(record))[0]
    row["arms"]["adapted"]["forecast"]["penalized_ade_px"] = 2
    row["arms"]["frozen"]["forecast"]["penalized_ade_px"] = None
    row["common_visible_penalized_delta_px"] = None
    report = ev.summarize_task([row])
    assert report["paired_penalized_ade_delta_px"]["estimate"] is None
    assert report["full_population_penalized_delta_bounds_px"] == [-3, 2]
    assert report["paired_forecast_excluded"] == 1


def proxy_capture(s, arm, attempt):
    record = capture(s, arm, attempt)
    metadata, arrays = record.metadata, record.arrays
    metadata["tracker_proxy"] = dict(
        method="frozen-cotracker-point-v1",
        tracker_revision=metadata["tracker_revision"],
        validation="independent-human-review-pending",
        phase=metadata["forecast_phase"],
    )
    points = np.array([[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]])
    if arm == "adapted":
        points[-1] = [-9.0, 1.0]
    arrays["tracker_proxy_xy_px"] = points
    return record


def test_tracking_proxy_includes_out_of_bounds_and_preserves_unknown_identity():
    r = proxy_capture(start(1), "adapted", "abc")
    proxy = ev._tracking_proxy(r)
    assert proxy["ade_px"] == pytest.approx(10 / 3) and proxy["fde_px"] == 10
    assert proxy["visible_frames_with_out_of_bounds_coordinate"] == 1
    assert proxy["wrong_identity_frames"] is None and proxy["correct_identity_coverage"] is None
    r.arrays["executed_visible"][-1] = False
    assert ev._tracking_proxy(r)["fde_px"] is None
    r.arrays["executed_visible"][:] = False
    assert ev._tracking_proxy(r)["ade_px"] is None
    r.metadata["tracker_proxy"]["tracker_revision"] = "wrong"
    with pytest.raises(ValueError, match="provenance"):
        ev._tracking_proxy(r)
    physical, _ = ev._summarize_arm(r, None)
    assert physical["success"] == r.metadata["success"] and physical["tracking_proxy"] is None
    assert "provenance" in physical["tracking_proxy_unavailable_reason"]


def test_tracking_proxy_scores_the_executed_prefix_and_fixed_endpoint():
    record = example()
    source = proxy_capture(start(0), "adapted", "abc")
    record.metadata["tracker_proxy"] = source.metadata["tracker_proxy"]
    record.arrays["tracker_proxy_xy_px"] = np.array([[2.0, 1.0], [3.0, 1.0], [-9.0, 1.0]])
    ev.validate_record(record)
    score = ev._tracking_proxy(record)
    assert score["ade_px"] == 1.5 and score["fde_px"] is None
    assert score["visible_frames_with_out_of_bounds_coordinate"] == 0
    record.arrays["executed_row"] = np.array([0, 2])
    with pytest.raises(ValueError, match="Invalid executed prefix"):
        ev.validate_record(record)


def test_incremental_physical_results_and_optional_human_scoring(tmp_path):
    starts = [start(0), start(1)]
    options = dict(study_mode="autonomous_initial", model_id="fit-A", training_seed=8)
    calls = []

    def collect(s, arm, attempt):
        calls.append(s["start_id"])
        return proxy_capture(s, arm, attempt)

    def pause_after_first(report):
        if report["complete_pairs"] == 1:
            raise RuntimeError("simulated allocation expiry")

    with pytest.raises(RuntimeError, match="expiry"):
        ev.run_paired_evaluation(
            tmp_path, starts, capture=collect, on_progress=pause_after_first, **options
        )
    progress = json.loads((tmp_path / "progress.json").read_text())
    task = progress["tasks"]["lift"]
    assert (
        task["designated_starts"],
        task["complete_pairs"],
        task["pending_pairs"],
        task["infrastructure_missing"],
    ) == (2, 1, 1, 0)
    assert progress["capture_complete"] is False and progress["physical_results_complete"] is False
    assert progress["starts"][1]["status"] == "pending"
    assert task["delta_pp"] is None and task["observed_success_delta_pp"]["estimate"] == 100
    assert task["full_population_success_delta_bounds_pp"] == [0, 100]
    assert (tmp_path / progress["starts"][0]["media"] / "native-comparison.gif").is_file()
    report = ev.run_paired_evaluation(tmp_path, starts, capture=collect, **options)
    assert calls == ["s0", "s0", "s1", "s1"]
    assert report["capture_complete"] and report["physical_results_complete"]
    assert report["forecast_proxy_available"] and report["independent_forecast_review_pending"]
    assert report["tasks"]["lift"]["paired_tracking_proxy_delta_px"]["fde_px"]["estimate"] == 10
    assert report["tasks"]["lift"]["paired_secondary_forecast_differences"]["fde_px"]["estimate"] is None
    machine = (tmp_path / "physical-results.json").read_bytes()
    progress = (tmp_path / "progress.json").read_bytes()
    labels = tmp_path / "review"
    labels.mkdir()
    (labels / "protocol.txt").write_text("Record the object center in both videos.")
    (labels / "manifest.json").write_text(
        json.dumps(
            dict(
                kind="independent_human",
                blinded=True,
                protocol_file="protocol.txt",
                protocol_sha256=ev._sha(labels / "protocol.txt"),
            )
        )
    )
    for slot in (tmp_path / "pairs").iterdir():
        for arm in ev.ARMS:
            record = ev.load_record(slot / arm)
            (labels / (record.metadata["attempt_id"] + ".json")).write_text(json.dumps(readout(record)))
    reviewed = ev.run_paired_evaluation(tmp_path, starts, readout=labels, **options)
    assert reviewed["tasks"]["lift"]["paired_secondary_forecast_differences"]["fde_px"]["estimate"] == 0
    assert reviewed["independent_forecast_review_pending"] and not reviewed["forecast_readout_pending"]
    assert (tmp_path / "physical-results.json").read_bytes() == machine
    assert (tmp_path / "progress.json").read_bytes() == progress


def test_autonomous_retired_infrastructure_and_missing_proxy(tmp_path):
    def collect(s, arm, attempt):
        if s["start_id"] == "s0":
            raise ev.UnrecoverablePair("Documented terminal infrastructure interruption")
        return capture(s, arm, attempt)

    report = ev.run_paired_evaluation(
        tmp_path,
        [start(0), start(1)],
        model_id="fit-A",
        training_seed=8,
        study_mode="autonomous_initial",
        capture=collect,
    )
    assert report["capture_complete"] and not report["physical_results_complete"]
    assert report["infrastructure_missing"] == 1 and report["pending_pairs"] == 0
    assert not report["forecast_proxy_available"] and report["independent_forecast_review_pending"]


def test_between_seed_context_strata_preserve_outcomes_and_separate_comparisons():
    def fit(seed, delta, lift_context):
        tasks = {}
        rows = []
        for task, context in (("lift", lift_context), ("push", "identical")):
            rows.append(
                dict(
                    start(0),
                    task=task,
                    start_id=task,
                    context_sha256=context,
                    status="complete",
                    arms={"frozen": {}, "adapted": {}},
                )
            )
            tasks[task] = dict(
                delta_pp=delta,
                observed_success_delta_pp={"estimate": delta},
                paired_outcomes={"rescue": int(delta > 0)},
                designated_starts=1,
                complete_pairs=1,
                paired_penalized_ade_delta_px={"estimate": None},
            )
        return dict(training_seed=seed, starts=rows, tasks=tasks)

    runs = [fit(0, 0, "A"), fit(1, 10, "A"), fit(2, 20, "B")]
    with pytest.raises(ValueError, match="different held-out observation contexts"):
        ev.summarize_training_seeds(runs)
    grouped = ev.summarize_training_seeds(runs, context_policy="stratify")
    lift = grouped["lift"]
    assert lift["delta_pp"]["per_seed"] == {"0": 0, "1": 10, "2": 20}
    assert lift["delta_pp"]["run_mean"] is lift["delta_pp"]["between_training_seed_sd"] is None
    info = lift["context_aggregation"]
    assert info["status"] == "stratified" and info["conflicting_start_ids"] == ["lift"]
    assert [s["training_seeds"] for s in info["strata"]] == [[0, 1], [2]]
    assert [s["metrics"]["delta_pp"]["run_mean"] for s in info["strata"]] == [5, 20]
    assert info["per_seed_outcomes"]["2"]["paired_outcomes"] == {"rescue": 1}
    assert grouped["push"]["context_aggregation"]["status"] == "compatible"
    assert (
        grouped["push"]["delta_pp"]["run_mean"]
        == grouped["push"]["delta_pp"]["between_training_seed_sd"]
        == 10
    )
    # An unknown context cannot establish compatibility with either measured group.
    runs[1]["starts"][0]["context_sha256"] = None
    groups = ev.summarize_training_seeds(runs, context_policy="stratify")["lift"]["context_aggregation"][
        "strata"
    ]
    assert len(groups) == 3 and groups[1]["missing_context_start_ids"] == ["lift"]
