"""Collect held-out pairs and score native execution and independent landmark annotations."""

from collections import defaultdict
import fcntl
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from uuid import uuid4

import numpy as np

from .data import load_record, paired_success, save_record, trajectory_scores, validate_record
from .data.cohorts import _start_signature
from .data.records import require
from .publication_media import ARMS, SELECTION, render_pair_media, representative_media


RESAMPLES = 10_000
ANNOTATION_STATUSES = ("correct", "missing", "wrong_identity")


class UnrecoverablePair(Exception):
    """Explicitly retire a designated pair after both-arm infrastructure retries are exhausted."""


def _json(path, value):
    with NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as f:
        temporary = Path(f.name)
        try:
            json.dump(value, f, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
            temporary.replace(path)
            _sync_directory(path.parent)
        finally:
            temporary.unlink(missing_ok=True)


def _sync_directory(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _read(path):
    return json.loads(path.read_text())


def _sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _lock_spec(path, value):
    if path.exists():
        require(_read(path) == value, f"Changed locked evaluation specification in {path.name}")
    else:
        _json(path, value)


def _image_digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def _annotation_binding(record):
    m, a = record.metadata, record.arrays
    return dict(
        attempt_id=m["attempt_id"],
        target_id=m["target_id"],
        phase=m["forecast_phase"],
        image_hw=m["image_hw"],
        forecast_tick=a["forecast_tick"].tolist(),
        forecast_rgb_sha256=_image_digest(a["forecast_rgb"]),
        executed_rgb_sha256=_image_digest(a[m["forecast_phase"] + "_rgb"]),
    )


def _score_annotation(record, labels):
    """Read one row per forecast tick from a separate human readout.

    Every row carries tick, imagined_status, imagined_xy_px, executed_visible and
    executed_xy_px. Supply null coordinates for absent landmarks. Executed human
    observations audit simulator visibility and projected positions.
    """
    binding = _annotation_binding(record)
    require(
        labels.get("binding") == binding, "Annotation differs from the recorded images, target or ticks"
    )
    require(
        isinstance(labels.get("reader"), str) and labels["reader"].strip(),
        "Identify the independent reader",
    )
    rows, arrays = labels["frames"], record.arrays
    ticks = arrays["forecast_tick"]
    require(
        isinstance(rows, list) and [r.get("tick") for r in rows] == ticks.tolist(),
        "Supply one annotation per native forecast tick in order",
    )
    count = len(ticks)
    n = len(arrays["executed_visible"])
    visible = arrays["executed_visible"]
    xy = np.zeros((count, 2), dtype=float)
    measured = np.zeros(count, dtype=bool)
    frame_errors, actual_agreement = [], []
    statuses = []
    pixel_limit = np.asarray(binding["image_hw"][::-1])

    def point(value):
        position = np.asarray(value)
        require(
            position.shape == (2,)
            and position.dtype.kind in "fiu"
            and np.isfinite(position).all()
            and (position >= 0).all()
            and (position < pixel_limit).all(),
            "Invalid annotated pixel coordinate",
        )
        return position

    for i, row in enumerate(rows):
        status = row.get("imagined_status")
        require(
            status in ANNOTATION_STATUSES,
            "Declare correct, missing or wrong_identity for each imagined frame",
        )
        statuses.append(status)
        if status == "correct":
            xy[i] = point(row["imagined_xy_px"])
            measured[i] = True
        else:
            require(
                row["imagined_xy_px"] is None,
                "Supply null target coordinates for missing or wrong identity",
            )
        observed = row["executed_visible"]
        if i >= n:
            require(
                observed is None and row["executed_xy_px"] is None, "No executed frame exists at this tick"
            )
        else:
            require(type(observed) is bool, "Annotate executed visibility")
            actual_agreement.append(bool(observed == visible[i]))
            if observed:
                actual_xy = point(row["executed_xy_px"])
                if visible[i]:
                    frame_errors.append(float(np.linalg.norm(actual_xy - arrays["target_xy_px"][i])))
            else:
                require(
                    row["executed_xy_px"] is None, "Occluded executed landmarks require null coordinates"
                )
    score = trajectory_scores(record, xy, measured)
    status = np.asarray(statuses, dtype=str)[:n]
    score.update(
        readout="independent_human_annotations",
        reader=labels["reader"],
        missing=int(np.sum(visible & (status == "missing"))),
        wrong_identity=int(np.sum(visible & (status == "wrong_identity"))),
        executed_visibility_agreement=float(np.mean(actual_agreement)) if actual_agreement else None,
        executed_annotation_projection_error_px=float(np.mean(frame_errors)) if frame_errors else None,
    )
    error = np.full(n, score["diagonal_px"])
    match = measured[:n] & visible
    error[match] = np.linalg.norm(xy[:n][match] - arrays["target_xy_px"][match], axis=1)
    return score, error


def _manual_readout(directory):
    """Use manifest.json with kind independent_human, blinded true, and a frozen protocol.

    protocol_file and protocol_sha256 identify the external readout rules. Save label
    JSON files as <attempt_id>.json. A missing file keeps that arm pending. No local
    threshold grants a qualification or changes the independently supplied evidence.
    """
    if directory is None:
        return None
    root = Path(directory)
    manifest = _read(root / "manifest.json")
    require(
        manifest.get("kind") == "independent_human" and manifest.get("blinded") is True,
        "Supply independently obtained, blinded human readouts",
    )
    path = (root / manifest["protocol_file"]).resolve()
    require(
        path.is_relative_to(root.resolve())
        and path.is_file()
        and path.stat().st_size > 0
        and _sha(path) == manifest.get("protocol_sha256"),
        "Invalid independent readout protocol",
    )
    return dict(
        directory=root,
        protocol_sha256=manifest["protocol_sha256"],
        manifest_sha256=_sha(root / "manifest.json"),
    )


def _tracking_proxy(record):
    """Measure point-tracker discrepancy on simulator-visible frames with no identity filter."""
    m, a = record.metadata, record.arrays
    provenance = m.get("tracker_proxy")
    points = a.get("tracker_proxy_xy_px")
    if provenance is None and points is None:
        return None
    require(
        isinstance(provenance, dict)
        and provenance.get("method") == "frozen-cotracker-point-v1"
        and provenance.get("validation") == "independent-human-review-pending"
        and provenance.get("tracker_revision") == m["tracker_revision"]
        and provenance.get("phase") == m["forecast_phase"],
        "Invalid tracking-proxy provenance",
    )
    require(
        isinstance(points, np.ndarray)
        and points.dtype.kind == "f"
        and points.shape == (len(a["forecast_tick"]), 2)
        and np.isfinite(points).all(),
        "Supply finite native tracking-proxy coordinates for every generated frame",
    )
    visible = a["executed_visible"]
    native_rows = a["executed_row"]
    aligned = points[native_rows].astype(np.float64)
    h, w = m["image_hw"]
    outside = np.any((aligned < 0) | (aligned >= [w, h]), axis=1)
    distances = np.linalg.norm(aligned - a["target_xy_px"], axis=1)
    endpoint = (native_rows == m["native_horizon"] - 1) & visible
    return dict(
        method=provenance["method"],
        tracker_revision=m["tracker_revision"],
        validation=provenance["validation"],
        imagined_target_identity="unverified",
        imagined_target_visibility="unverified",
        correct_identity_coverage=None,
        wrong_identity_frames=None,
        executed_visible_frames=int(visible.sum()),
        empty_executed_visible=not bool(visible.any()),
        visible_frames_with_out_of_bounds_coordinate=int((outside & visible).sum()),
        ade_px=float(distances[visible].mean()) if visible.any() else None,
        fde_px=float(distances[endpoint].item()) if endpoint.any() else None,
    )


def _summarize_arm(record, readout):
    m, a = record.metadata, record.arrays
    outcome = m.get("outcome", {})
    visible = a["executed_visible"]
    total = len(a["forecast_rgb"])
    n = len(visible)
    xyz = a["target_xyz"]
    distance = float(np.linalg.norm(xyz[-1] - xyz[0]) * 100) if n else None
    displacement = None
    if "initial_target_xyz" in a and "final_native_target_xyz" in a:
        require(
            all(a[k].shape == (3,) for k in ("initial_target_xyz", "final_native_target_xyz")),
            "Invalid native endpoint positions",
        )
        displacement = float(np.linalg.norm(a["final_native_target_xyz"] - a["initial_target_xyz"]) * 100)

    def centimeters(name):
        val = outcome.get(name)
        return None if val is None else float(val) * 100

    diagnostic_lift = outcome.get("terminal_lift_3cm")
    if diagnostic_lift is None and m["task"] == "lift" and outcome.get("lift_m") is not None:
        diagnostic_lift = outcome["lift_m"] >= 0.03
    unavailable_reason = m.get("tracker_proxy_unavailable_reason")
    try:
        proxy = _tracking_proxy(record)
    except ValueError as exc:
        proxy = None
        unavailable_reason = f"Rejected tracking proxy: {exc}"
    arm = dict(
        attempt_id=m["attempt_id"],
        success=m["success"],
        generation_status=m["generation_status"],
        failure_reason=m.get("failure_reason"),
        executed_visible=int(visible.sum()),
        executed_frames=n,
        native_horizon=m["native_horizon"],
        native_frames=total,
        diagonal_px=float(np.hypot(*m["image_hw"])),
        image_hw=m["image_hw"],
        hz=m["hz"],
        forecast_phase=m["forecast_phase"],
        native_sampled_contact=bool(a["contact"].any()) if n else None,
        trial_contact=outcome.get("robot_contact"),
        off_table=outcome.get("off_table"),
        wrong_block=outcome.get("wrong_block"),
        stock_lift=outcome.get("stock_lift") if m["task"] == "lift" else None,
        terminal_lift_ge_3cm=diagnostic_lift,
        endpoint_executed_visible=(bool(visible[-1]) if n == m["native_horizon"] else False),
        native_displacement_cm=displacement,
        first_to_last_labeled_displacement_cm=distance,
        task_shortfall_cm=centimeters("task_shortfall_m"),
        goal_distance_cm=centimeters("goal_distance_m"),
        final_lift_cm=centimeters("lift_m") if m["task"] == "lift" else None,
        final_drawer_extension_cm=centimeters("extension_m") if m["task"] == "drawer" else None,
        annotation_binding=_annotation_binding(record),
        outcome_rules=m["outcome_rules"],
        tracking_proxy=proxy,
        tracking_proxy_unavailable_reason=unavailable_reason,
        baseline_profile=m.get("baseline_profile", m["sampler_settings"].get("collection_context")),
        stock_serving_comparison=m.get("frozen_native_reference"),
    )
    path = readout["directory"] / (m["attempt_id"] + ".json") if readout is not None else None
    if path is not None and path.exists():
        primary = _read(path)
        arm["forecast"], errors = _score_annotation(record, primary)
        second_path = path.parent / "second-reader" / path.name
        if second_path.is_file():
            second = _read(second_path)
            _score_annotation(record, second)
            require(second["reader"] != primary["reader"], "The blinded second reader must be distinct")
            statuses, distances, execution, executed_distances = [], [], [], []
            for one, two in zip(primary["frames"], second["frames"], strict=True):
                statuses.append(one["imagined_status"] == two["imagined_status"])
                if one["imagined_status"] == two["imagined_status"] == "correct":
                    distances.append(
                        float(np.linalg.norm(np.subtract(one["imagined_xy_px"], two["imagined_xy_px"])))
                    )
                if one["executed_visible"] is not None:
                    execution.append(one["executed_visible"] == two["executed_visible"])
                    if one["executed_visible"] and two["executed_visible"]:
                        executed_distances.append(
                            float(np.linalg.norm(np.subtract(one["executed_xy_px"], two["executed_xy_px"])))
                        )
            arm["forecast"]["second_reader"] = dict(
                reader=second["reader"],
                sha256=_sha(second_path),
                status_agreement=_mean(statuses),
                jointly_measured_frames=len(distances),
                mean_landmark_distance_px=_mean(distances),
                executed_visibility_agreement=_mean(execution),
                mean_executed_landmark_distance_px=_mean(executed_distances),
            )
        arm["forecast"]["annotation_sha256"] = _sha(path)
    else:
        arm["forecast"] = None
        errors = None
    return arm, errors


def _validate_arm(record, start, revision, attempt):
    validate_record(record, require_replay=True)
    m = record.metadata
    fields = {key: start[key] for key in ("start_id", "task", "family_id", "sampling_seed")}
    require(
        all(m[k] == v for k, v in fields.items())
        and m["split"] == "test"
        and m["adapter_revision"] == revision
        and m["attempt_id"] == attempt,
        "Unexpected held-out arm identity",
    )
    require(
        m.get("scene_snapshot", {}).get("seed") == start["scene_seed"]
        and (
            "query_xy_px" not in start or np.array_equal(record.arrays["query_xy_px"], start["query_xy_px"])
        ),
        "Unexpected held-out reset or target query",
    )
    require(
        isinstance(m.get("outcome_rules"), dict) and bool(m["outcome_rules"]),
        "Record the task outcome rules",
    )
    if m["generation_status"] == "generated":
        require(
            len(record.arrays["executed_row"]) == m["native_horizon"]
            and m.get("outcome", {}).get("success") is m["success"],
            "Require full own-command execution and outcome",
        )


def _verify_context(records):
    b, a = (records[k] for k in ARMS)
    require(
        _start_signature(b) == _start_signature(a)
        and all(b.metadata[k] == a.metadata[k] for k in ("scene_snapshot", "outcome_rules")),
        "Mismatched paired reset, history, sampler or outcome rules",
    )


def _score_pair(start, records, readout, media):
    arms, errors = {}, {}
    for key in ARMS:
        arms[key], errors[key] = _summarize_arm(records[key], readout)
    success = tuple(arms[k]["success"] for k in ARMS)
    label = {
        (True, True): "both_success",
        (False, False): "both_failure",
        (False, True): "rescue",
        (True, False): "regression",
    }[success]
    common = None
    n = min(len(r.arrays["executed_visible"]) for r in records.values())
    mask = (
        records["frozen"].arrays["executed_visible"][:n] & records["adapted"].arrays["executed_visible"][:n]
    )
    if mask.any() and all(e is not None for e in errors.values()):
        common = float((errors["adapted"][:n][mask] - errors["frozen"][:n][mask]).mean())
    return dict(
        start,
        arms=arms,
        paired_outcome=label,
        media=media,
        common_visible_frames=int(mask.sum()),
        context_sha256=hashlib.sha256(
            _start_signature(records["frozen"])
            + json.dumps(
                [records["frozen"].metadata["scene_snapshot"], records["frozen"].metadata["outcome_rules"]],
                sort_keys=True,
                allow_nan=False,
            ).encode()
        ).hexdigest(),
        common_visible_penalized_delta_px=common,
    )


def _mean(values):
    present = [v for v in values if v is not None]
    return float(np.mean(present)) if present else None


def _bootstrap(values, families, seed):
    """Resample entire families and estimate the start-weighted paired mean."""
    groups = defaultdict(list)
    for value, family in zip(values, families, strict=True):
        groups[family].append(value)
    groups = list(groups.values())
    sums = np.array([sum(v for v in g if v is not None) for g in groups])
    counts = np.array([sum(v is not None for v in g) for g in groups])
    result = dict(
        estimate=_mean(values),
        interval_95=None,
        families=len(groups),
        supported_families=int(np.count_nonzero(counts)),
        supported_starts=int(counts.sum()),
        resamples=RESAMPLES,
        valid_resamples=0,
        seed=seed,
    )
    if np.count_nonzero(counts) < 2:
        return result
    rng = np.random.default_rng(seed)
    means = []
    block = max(1, min(256, 1_000_000 // len(groups)))
    for offset in range(0, RESAMPLES, block):
        choices = rng.integers(len(groups), size=(min(block, RESAMPLES - offset), len(groups)))
        sup = counts[choices].sum(axis=1)
        means.extend((sums[choices].sum(axis=1)[sup > 0] / sup[sup > 0]).tolist())
    result.update(interval_95=np.quantile(means, [0.025, 0.975]).tolist(), valid_resamples=len(means))
    return result


def _arm_summary(arms):
    metrics = (
        "native_displacement_cm",
        "first_to_last_labeled_displacement_cm",
        "native_sampled_contact",
        "trial_contact",
        "task_shortfall_cm",
        "goal_distance_cm",
        "final_lift_cm",
        "final_drawer_extension_cm",
        "off_table",
        "stock_lift",
        "terminal_lift_ge_3cm",
        "wrong_block",
    )
    scored = [a["forecast"] for a in arms if a["forecast"] is not None]
    proxies = [a["tracking_proxy"] for a in arms if a.get("tracking_proxy") is not None]
    return dict(
        completed_arms=len(arms),
        tracking_proxy=dict(
            arms_with_coordinates=len(proxies),
            scored_starts=sum(p["ade_px"] is not None for p in proxies),
            scored_endpoints=sum(p["fde_px"] is not None for p in proxies),
            executed_visible_frames=sum(p["executed_visible_frames"] for p in proxies),
            visible_frames_with_out_of_bounds_coordinate=sum(
                p["visible_frames_with_out_of_bounds_coordinate"] for p in proxies
            ),
            means_by_start={k: _mean([p[k] for p in proxies]) for k in ("ade_px", "fde_px")},
        ),
        empty_executed_visible=sum(a["executed_visible"] == 0 for a in arms),
        empty_executed_visible_rate=_mean([a["executed_visible"] == 0 for a in arms]),
        generated=sum(a["generation_status"] == "generated" for a in arms),
        executed_visible_frames=sum(a["executed_visible"] for a in arms),
        starts_with_annotations=len(scored),
        forecast_readout_pending=sum(a["forecast"] is None and a["executed_visible"] > 0 for a in arms),
        measured_frames=sum(s["measurable"] for s in scored),
        missing_frames=sum(s["missing"] for s in scored),
        wrong_identity_frames=sum(s["wrong_identity"] for s in scored),
        empty_measurable_starts=sum(s["empty_measurable"] for s in scored),
        unseen_executed_endpoints=sum(not a["endpoint_executed_visible"] for a in arms),
        measured_fixed_endpoints=sum(not s["endpoint_missing"] for s in scored),
        missing_fixed_endpoints_among_annotated=sum(s["endpoint_missing"] for s in scored),
        endpoints_awaiting_readout=sum(
            a["endpoint_executed_visible"] and a["forecast"] is None for a in arms
        ),
        second_reader_starts=sum("second_reader" in s for s in scored),
        forecast_means_by_start={
            k: _mean([s[k] for s in scored]) for k in ("ade_px", "fde_px", "penalized_ade_px", "coverage")
        },
        execution_means_by_start={
            k: {"mean": _mean([a[k] for a in arms]), "starts": sum(a[k] is not None for a in arms)}
            for k in metrics
        },
    )


def summarize_task(rows, *, bootstrap_seed=0, motion_cutpoints_cm=(), image_hw=None):
    require(rows and len({r["task"] for r in rows}) == 1, "Summarize one nonempty task at a time")
    complete = [r for r in rows if r.get("arms") is not None]
    families = [r["family_id"] for r in rows]
    cells = (
        paired_success(*({r["start_id"]: r["arms"][k]["success"] for r in complete} for k in ARMS))
        if complete
        else {
            "both_success": 0,
            "both_failure": 0,
            "rescue": 0,
            "regression": 0,
            "starts": 0,
            "delta_pp": None,
        }
    )
    success, delta, common, low, high = [], [], [], [], []
    shapes = {tuple(r["arms"]["frozen"]["image_hw"]) for r in complete}
    if image_hw is not None:
        shapes.add(tuple(image_hw))
    require(len(shapes) <= 1, "Report each native resolution separately")
    diagonal = float(np.hypot(*next(iter(shapes)))) if shapes else None
    motion = defaultdict(list)
    for r in rows:
        if r.get("arms") is None:
            success.append(None)
            delta.append(None)
            common.append(None)
            low.append(-diagonal if diagonal is not None else None)
            high.append(diagonal)
            continue
        b, a = (r["arms"][k] for k in ARMS)
        success.append(100 * (int(a["success"]) - int(b["success"])))
        bp, ap = [arm["forecast"]["penalized_ade_px"] if arm["forecast"] else None for arm in (b, a)]
        value = ap - bp if ap is not None and bp is not None else None
        delta.append(value)
        common.append(r["common_visible_penalized_delta_px"])
        low.append((ap if ap is not None else 0) - (bp if bp is not None else diagonal))
        high.append((ap if ap is not None else diagonal) - (bp if bp is not None else 0))
        disp = b["native_displacement_cm"]
        if disp is not None:
            motion[int(np.searchsorted(motion_cutpoints_cm, disp, side="right"))].append(
                (value, r["family_id"])
            )
    missing = len(rows) - len(complete)
    known = sum(v for v in success if v is not None)
    success_ci = _bootstrap(success, families, bootstrap_seed)

    def paired_metric(field, metric):
        differences = []
        for row in rows:
            pair = row.get("arms")
            values = [((pair[k].get(field) or {}).get(metric) if pair else None) for k in ARMS]
            differences.append(values[1] - values[0] if None not in values else None)
        return _bootstrap(differences, families, bootstrap_seed)

    secondary = {metric: paired_metric("forecast", metric) for metric in ("ade_px", "fde_px", "coverage")}
    proxy = {metric: paired_metric("tracking_proxy", metric) for metric in ("ade_px", "fde_px")}
    pending = sum(r.get("status") == "pending" for r in rows)
    return dict(
        task=rows[0]["task"],
        paired_tracking_proxy_delta_px=proxy,
        paired_secondary_forecast_differences=secondary,
        designated_starts=len(rows),
        complete_pairs=len(complete),
        pending_pairs=pending,
        infrastructure_missing=missing - pending,
        paired_outcomes=cells,
        success_by_arm={
            k: dict(
                successes=sum(r["arms"][k]["success"] for r in complete),
                observed_rate=_mean([r["arms"][k]["success"] for r in complete]),
            )
            for k in ARMS
        },
        delta_pp=known / len(rows) if missing == 0 else None,
        observed_success_delta_pp=success_ci,
        full_population_success_delta_bounds_pp=[
            (known - 100 * missing) / len(rows),
            (known + 100 * missing) / len(rows),
        ],
        paired_penalized_ade_delta_px=_bootstrap(delta, families, bootstrap_seed),
        paired_forecast_excluded=sum(v is None for v in delta),
        full_population_penalized_delta_bounds_px=[_mean(low), _mean(high)]
        if diagonal is not None
        else None,
        common_visible_penalized_delta_px=_bootstrap(common, families, bootstrap_seed),
        baseline_motion_cutpoints_cm=list(motion_cutpoints_cm),
        baseline_motion_strata={
            str(k): _bootstrap([v for v, _ in items], [f for _, f in items], bootstrap_seed)
            for k, items in motion.items()
        }
        if motion_cutpoints_cm
        else {},
        arms={k: _arm_summary([r["arms"][k] for r in complete]) for k in ARMS},
    )


def _collect_pair(root, slot, start, model_id, capture, pause):
    """Commit both arms together, retaining unfinished attempts under interrupted/."""
    receipt = slot / "pair.json"
    if receipt.is_file():
        saved = _read(receipt)
        require(saved["start"] == start, "Changed saved start")
        return saved
    require(capture is not None, f"Capture required for start {start['start_id']}")
    pause()
    interrupted = root / "interrupted"
    interrupted.mkdir(exist_ok=True)
    stage = interrupted / uuid4().hex
    stage.mkdir()
    attempts = {arm: uuid4().hex for arm in ARMS}
    _json(stage / "reservation.json", dict(start=start, attempts=attempts))
    records = {}
    hashes = {}
    try:
        for arm, revision in zip(ARMS, ("frozen", model_id), strict=True):
            pause()
            record = capture(dict(start), arm, attempts[arm])
            _validate_arm(record, start, revision, attempts[arm])
            save_record(stage / arm, record)
            hashes[arm] = {name: _sha(stage / arm / name) for name in ("metadata.json", "arrays.npz")}
            for filename in hashes[arm]:
                with (stage / arm / filename).open("rb") as stream:
                    os.fsync(stream.fileno())
            _sync_directory(stage / arm)
            records[arm] = record
        _verify_context(records)
    except UnrecoverablePair as e:
        require(str(e).strip(), "Document the unrecoverable infrastructure interruption")
        result = dict(start=start, attempts=attempts, missing=True, reason=str(e))
    except Exception as exc:
        _json(
            stage / "interruption.json",
            dict(start_id=start["start_id"], arm=arm, error=type(exc).__name__, reason=str(exc)),
        )
        raise
    else:
        result = dict(start=start, attempts=attempts, missing=False, hashes=hashes)
    _json(stage / "pair.json", result)
    stage.rename(slot)
    _sync_directory(slot.parent)
    _sync_directory(interrupted)
    return result


def _load_pair(slot, receipt, start, model_id):
    records = {}
    for arm, revision in zip(ARMS, ("frozen", model_id), strict=True):
        for filename in ("metadata.json", "arrays.npz"):
            require(
                _sha(slot / arm / filename) == receipt["hashes"][arm][filename],
                "Changed raw evaluation record",
            )
        record = load_record(slot / arm, require_replay=True)
        _validate_arm(record, start, revision, receipt["attempts"][arm])
        records[arm] = record
    _verify_context(records)
    return records


def _publish_media(slot, records, training_seed):
    path = slot / "media"
    if not path.exists():
        with TemporaryDirectory(dir=slot) as directory:
            stage = Path(directory) / "media"
            render_pair_media(stage, records, training_seed=training_seed)
            stage.rename(path)


def _annotation_kit(root, slot, records):
    """Give readers anonymous frame sequences, the target query and an empty annotation form."""
    for arm, record in records.items():
        a, m = record.arrays, record.metadata
        if not len(a["forecast_rgb"]):
            continue
        destination = root / m["attempt_id"]
        if destination.exists():
            continue
        with TemporaryDirectory(dir=root) as directory:
            stage = Path(directory) / "readout"
            stage.mkdir()
            source = slot / "media" / arm
            for src, dest in (
                ("start.png", "start.png"),
                ("imagined.png", "imagined.png"),
                (f"executed-{m['forecast_phase']}.png", "executed.png"),
            ):
                os.link(source / src, stage / dest)
            form = dict(
                binding=_annotation_binding(record),
                reader=None,
                instruction=m["instruction"],
                landmark=m["landmark"],
                query_xy_px=a["query_xy_px"].tolist(),
                frames=[
                    dict(
                        tick=int(t),
                        imagined_status=None,
                        imagined_xy_px=None,
                        executed_visible=None,
                        executed_xy_px=None,
                    )
                    for t in a["forecast_tick"]
                ],
            )
            _json(stage / "form.json", form)
            stage.rename(destination)


def _readout_review(root, registry_sha, manual, rows):
    """Report an external review only when its scope and evidence match this dataset."""
    references = []
    for row in rows:
        for arm in (row.get("arms") or {}).values():
            score = arm["forecast"]
            if score is not None:
                references.append(
                    [
                        arm["attempt_id"],
                        score["annotation_sha256"],
                        score.get("second_reader", {}).get("sha256"),
                    ]
                )
    annotation_hash = hashlib.sha256(json.dumps(sorted(references)).encode()).hexdigest()
    scope = dict(
        registry_sha256=registry_sha,
        annotations_sha256=annotation_hash,
        protocol_sha256=manual["protocol_sha256"] if manual else None,
    )
    result = dict(
        status="awaiting_external_review",
        scope=scope,
        blinded_second_reader_arms=sum(second is not None for _, _, second in references),
    )
    if manual is None:
        return result
    path = manual["directory"] / f"{registry_sha}.qualification.json"
    if not path.exists():
        return result
    review = _read(path)
    require(
        review.get("scope") == scope and result["blinded_second_reader_arms"] > 0,
        "Readout review requires matching labels and blinded second-reader evidence",
    )
    require(
        review.get("decision") in ("accepted", "rejected")
        and isinstance(review.get("reviewer"), str)
        and review["reviewer"].strip(),
        "Identify the external reviewer and readout decision",
    )
    evidence = (path.parent / review["evidence_file"]).resolve()
    require(
        evidence.is_relative_to(path.parent.resolve())
        and evidence.is_file()
        and evidence.stat().st_size > 0
        and _sha(evidence) == review.get("evidence_sha256"),
        "Readout review evidence changed",
    )
    result.update(
        status="externally_" + review["decision"],
        reviewer=review["reviewer"],
        decision_sha256=_sha(path),
        evidence_sha256=_sha(evidence),
    )
    return result


def _validate_starts(starts):
    require(starts, "Declare the held-out registry")
    ids, owners, settings = set(), {}, set()
    for s in starts:
        require(
            s["task"] in ("lift", "push", "drawer")
            and all(isinstance(s[k], str) and s[k].strip() for k in ("start_id", "family_id"))
            and all(type(s[k]) is int and s[k] >= 0 for k in ("sampling_seed", "scene_seed")),
            "Invalid held-out start identity",
        )
        require(s.get("split", "test") == "test", "Held-out registry contains a source start")
        geom = (s["task"], s["scene_seed"])
        key = (*geom, s["sampling_seed"])
        require(s["start_id"] not in ids and key not in settings, "Repeated held-out start")
        ids.add(s["start_id"])
        settings.add(key)
        require(
            owners.setdefault(geom, s["family_id"]) == s["family_id"], "One scene has multiple family IDs"
        )
    return starts


def _evaluation_report(root, specification, registry_sha, rows, manual=None):
    by_task = defaultdict(list)
    for row in rows:
        by_task[row["task"]].append(row)
    tasks = {
        task: summarize_task(
            group,
            bootstrap_seed=specification["bootstrap_seed"],
            motion_cutpoints_cm=specification["motion_cutpoints_cm"],
        )
        for task, group in by_task.items()
    }
    complete = sum(row.get("arms") is not None for row in rows)
    pending = sum(row.get("status") == "pending" for row in rows)
    missing = len(rows) - complete - pending
    arms = [arm for row in rows for arm in (row.get("arms") or {}).values()]
    pending_labels = any(arm["forecast"] is None and arm["executed_visible"] > 0 for arm in arms)
    review = _readout_review(root, registry_sha, manual, rows)
    scoreable = any(arm["executed_visible"] > 0 for arm in arms)
    proxy_available = any((arm.get("tracking_proxy") or {}).get("ade_px") is not None for arm in arms)
    return dict(
        version=1,
        study_mode=specification.get("study_mode", "independently_reviewed"),
        model_id=specification["model_id"],
        training_seed=specification["training_seed"],
        registry_sha256=registry_sha,
        designated_starts=len(rows),
        complete_pairs=complete,
        pending_pairs=pending,
        infrastructure_missing=missing,
        capture_complete=pending == 0,
        physical_results_complete=complete == len(rows),
        forecast_proxy_available=proxy_available,
        physical_outcome_measurement="Simulator task predicate after each method executes its own commands and the fixed continuation.",
        tracking_proxy_measurement="Raw 2D distance in pixels between the frozen tracker point on the imagined image and the projected target on an executed-visible image. The fixed endpoint defines FDE.",
        tracking_proxy_identity_and_visibility="Independent annotation is required to establish imagined target identity and visibility.",
        interval_scope="Percentile bootstrap over scene families conditional on this fitted model and the available supported starts.",
        independent_forecast_review_pending=(
            pending > 0 or pending_labels or (scoreable and review["status"] != "externally_accepted")
        ),
        readout_protocol_sha256=manual["protocol_sha256"] if manual else None,
        forecast_readout_pending=pending_labels,
        readout_qualification=review,
        tasks=tasks,
        starts=rows,
        media=representative_media(rows),
    )


def _incremental_evaluation(root, specification, capture, readout, pause, on_progress):
    starts = specification["starts"]
    slots = [root / "pairs" / f"{index:06d}" for index in range(len(starts))]
    kit = root / "blinded-readout"
    kit.mkdir(exist_ok=True)
    slots[0].parent.mkdir(exist_ok=True)
    registry_sha = _sha(root / "registry.json")
    model_id, seed = specification["model_id"], specification["training_seed"]
    rows = [dict(start, status="pending", arms=None, paired_outcome=None) for start in starts]
    progress = root / "progress.json"
    machine_path = root / "physical-results.json"

    def publish():
        report = _evaluation_report(root, specification, registry_sha, rows)
        _json(progress, report)
        # The callback may pause or fail after the report reaches durable storage.
        if on_progress is not None:
            on_progress(report)
        return report

    if not progress.exists():
        publish()
    previous = _read(progress)
    require(previous["registry_sha256"] == registry_sha, "Progress belongs to a different registry")
    previously_terminal = previous["complete_pairs"] + previous["infrastructure_missing"]
    for index, (start, slot) in enumerate(zip(starts, slots, strict=True)):
        pause()
        receipt = _collect_pair(root, slot, start, model_id, capture, pause)
        if receipt["missing"]:
            row = dict(
                start,
                status="infrastructure_missing",
                arms=None,
                paired_outcome=None,
                infrastructure_reason=receipt["reason"],
            )
        else:
            records = _load_pair(slot, receipt, start, model_id)
            _publish_media(slot, records, seed)
            _annotation_kit(kit, slot, records)
            row = _score_pair(start, records, None, str((slot / "media").relative_to(root)))
            row["status"] = "complete"
            del records
        rows[index] = row
        if index + 1 <= previously_terminal:
            require(row == previous["starts"][index], "Previously published physical measurements changed")
        else:
            publish()
    machine = _evaluation_report(root, specification, registry_sha, rows)
    _lock_spec(
        root / "capture-complete.json",
        dict(
            registry_sha256=registry_sha,
            designated_starts=len(starts),
            infrastructure_missing=machine["infrastructure_missing"],
        ),
    )
    _lock_spec(machine_path, machine)
    if readout is None:
        if not (root / "evaluation.json").exists():
            _json(root / "evaluation.json", machine)
        return machine

    # Independent scoring reads the same immutable records after the physical results are final.
    manual = _manual_readout(readout)
    _lock_spec(
        root / "readout-protocol.json",
        dict(protocol_sha256=manual["protocol_sha256"], manifest_sha256=manual["manifest_sha256"]),
    )
    for index, (start, slot) in enumerate(zip(starts, slots, strict=True)):
        pause()
        if rows[index]["arms"] is None:
            continue
        records = _load_pair(slot, _read(slot / "pair.json"), start, model_id)
        rows[index] = dict(_score_pair(start, records, manual, rows[index]["media"]), status="complete")
        del records
    reviewed = _evaluation_report(root, specification, registry_sha, rows, manual)
    _json(root / "evaluation.json", reviewed)
    return reviewed


def run_paired_evaluation(
    output,
    starts,
    *,
    model_id,
    training_seed,
    capture=None,
    readout=None,
    bootstrap_seed=0,
    motion_cutpoints_cm=(),
    pause=lambda: None,
    study_mode="independently_reviewed",
    on_progress=None,
):
    """Evaluate one selected model on its locked starts; pass capture=None to rescore on CPU.

    capture(start, arm, attempt_id) returns a fully audited test Record after the
    method's own command chunk and the task's fixed continuation. Operational
    interruptions propagate and resume from the last committed pair. A capture
    provider may explicitly retire an unrecoverable pair with UnrecoverablePair.
    """
    starts = _validate_starts(list(starts))
    cutpoints = list(motion_cutpoints_cm)
    require(
        all(type(x) in (int, float) and np.isfinite(x) and x > 0 for x in cutpoints)
        and sorted(set(cutpoints)) == cutpoints,
        "Declare increasing positive source motion cutpoints in cm",
    )
    require(
        isinstance(model_id, str) and model_id.strip() and model_id != "frozen",
        "Identify the adapted checkpoint",
    )
    require(
        all(type(s) is int and s >= 0 for s in (training_seed, bootstrap_seed)),
        "Invalid training or bootstrap seed",
    )
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    specification = dict(
        version=1,
        model_id=model_id,
        training_seed=training_seed,
        starts=starts,
        bootstrap_seed=bootstrap_seed,
        resamples=RESAMPLES,
        motion_cutpoints_cm=cutpoints,
        media_selection=SELECTION,
    )
    require(study_mode in ("independently_reviewed", "autonomous_initial"), "Unknown evaluation study mode")
    if study_mode == "autonomous_initial":
        specification["study_mode"] = study_mode
    with (root / "evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _lock_spec(root / "registry.json", specification)
        if study_mode == "autonomous_initial":
            return _incremental_evaluation(root, specification, capture, readout, pause, on_progress)
        manual = _manual_readout(readout)
        if manual is not None:
            _lock_spec(
                root / "readout-protocol.json",
                {
                    "protocol_sha256": manual["protocol_sha256"],
                    "manifest_sha256": manual["manifest_sha256"],
                },
            )
        elif (root / "readout-protocol.json").exists():
            raise ValueError("Supply the registered independent readout to rescore this run")
        pairs = root / "pairs"
        pairs.mkdir(exist_ok=True)
        kit = root / "blinded-readout"
        kit.mkdir(exist_ok=True)
        slots = [pairs / f"{index:06d}" for index in range(len(starts))]
        receipts = []
        for start, slot in zip(starts, slots, strict=True):
            pause()
            receipts.append(_collect_pair(root, slot, start, model_id, capture, pause))
        _lock_spec(
            root / "capture-complete.json",
            dict(
                registry_sha256=_sha(root / "registry.json"),
                designated_starts=len(starts),
                infrastructure_missing=sum(r["missing"] for r in receipts),
            ),
        )
        pause()
        rows = []
        by_task = defaultdict(list)
        for start, slot, receipt in zip(starts, slots, receipts, strict=True):
            pause()
            if receipt["missing"]:
                row = dict(start, arms=None, paired_outcome=None, infrastructure_reason=receipt["reason"])
            else:
                records = _load_pair(slot, receipt, start, model_id)
                _publish_media(slot, records, training_seed)
                _annotation_kit(kit, slot, records)
                row = _score_pair(start, records, manual, str((slot / "media").relative_to(root)))
                del records
            rows.append(row)
            by_task[start["task"]].append(row)
        tasks = {}
        for task, group in by_task.items():
            pause()
            tasks[task] = summarize_task(
                group, bootstrap_seed=bootstrap_seed, motion_cutpoints_cm=cutpoints
            )
        pending = any(
            arm["forecast"] is None and arm["executed_visible"] > 0
            for row in rows
            if row["arms"]
            for arm in row["arms"].values()
        )
        registry_sha = _sha(root / "registry.json")
        review = _readout_review(root, registry_sha, manual, rows)
        report = dict(
            version=1,
            model_id=model_id,
            training_seed=training_seed,
            registry_sha256=registry_sha,
            capture_complete=True,
            readout_protocol_sha256=manual["protocol_sha256"] if manual else None,
            forecast_readout_pending=pending,
            readout_qualification=review,
            tasks=tasks,
            starts=rows,
            media=representative_media(rows),
        )
        _json(root / "evaluation.json", report)
        return report


def _seed_metrics(reports, task, *, pool=True):
    observations = defaultdict(dict)
    for report in reports:
        seed = str(report["training_seed"])
        row = report["tasks"][task]
        proxy = row.get("paired_tracking_proxy_delta_px", {})
        observations["delta_pp"][seed] = row["delta_pp"]
        observations["observed_delta_pp"][seed] = row.get("observed_success_delta_pp", {}).get("estimate")
        for metric in ("ade_px", "fde_px"):
            key = "tracking_proxy_" + metric.removesuffix("_px") + "_delta_px"
            observations[key][seed] = proxy.get(metric, {}).get("estimate")
        observations["paired_penalized_ade_delta_px"][seed] = row["paired_penalized_ade_delta_px"][
            "estimate"
        ]
    result = {}
    for metric, by_seed in observations.items():
        values = [value for value in by_seed.values() if value is not None]
        result[metric] = dict(
            per_seed=by_seed,
            fitted_runs=len(values),
            run_mean=float(np.mean(values)) if pool and values else None,
            between_training_seed_sd=float(np.std(values, ddof=1)) if pool and len(values) > 1 else None,
        )
    return result


def summarize_training_seeds(reports, *, context_policy="strict"):
    """Describe seed variation for identical allocations and matching observation contexts.

    Strict comparison rejects conflicting observed contexts. The autonomous summary
    retains per-fit results and compares runs with the same task-specific context map.
    A run's scene-family interval remains conditional on its own fitted model.
    """
    reports = list(reports)
    require(context_policy in ("strict", "stratify"), "Choose strict or stratify for context comparisons")
    require(
        reports and len({r["training_seed"] for r in reports}) == len(reports),
        "Supply distinct training seeds",
    )
    fields = ("start_id", "task", "family_id", "scene_seed", "sampling_seed")
    template = [[row[k] for k in fields] for row in reports[0]["starts"]]
    require(
        all([[row[k] for k in fields] for row in r["starts"]] == template for r in reports),
        "Training runs require the same held-out settings and registry order",
    )
    summary = {}
    for task in reports[0]["tasks"]:
        signatures = defaultdict(set)
        groups = defaultdict(list)
        per_seed_outcomes = {}
        for report in reports:
            rows = [row for row in report["starts"] if row["task"] == task]
            mapping = tuple((row["start_id"], row.get("context_sha256")) for row in rows)
            for start_id, context in mapping:
                if context is not None:
                    signatures[start_id].add(context)
            # Missing context for a measured outcome prevents comparing that run to
            # another run. An infrastructure-missing row contributes no measured outcome.
            unknown = any(
                context is None and row.get("status") != "infrastructure_missing"
                for (_, context), row in zip(mapping, rows, strict=True)
            )
            seed = report["training_seed"]
            groups[(mapping, seed if unknown or not any(x[1] for x in mapping) else None)].append(report)
            values = report["tasks"][task]
            per_seed_outcomes[str(seed)] = {
                key: values[key]
                for key in (
                    "designated_starts",
                    "complete_pairs",
                    "pending_pairs",
                    "infrastructure_missing",
                    "success_by_arm",
                    "paired_outcomes",
                    "observed_success_delta_pp",
                )
                if key in values
            }
        conflicting = sorted(k for k, v in signatures.items() if len(v) > 1)
        if context_policy == "strict":
            require(not conflicting, "Training runs use different held-out observation contexts")
            summary[task] = _seed_metrics(reports, task)
            continue
        strata = []
        for (mapping, _), group in groups.items():
            strata.append(
                dict(
                    context_map_sha256=hashlib.sha256(json.dumps(mapping).encode()).hexdigest(),
                    training_seeds=[r["training_seed"] for r in group],
                    designated_starts=len(mapping),
                    complete_context_starts=sum(context is not None for _, context in mapping),
                    missing_context_start_ids=[start for start, context in mapping if context is None],
                    metrics=_seed_metrics(group, task),
                )
            )
        compatible = len(strata) == 1
        reason = (
            "The fitted runs have matching recorded contexts on the same available starts."
            if compatible
            else "Recorded contexts or available starts differ across fits. "
            "Only runs within each context group contribute to a shared mean or standard deviation."
        )
        result = _seed_metrics(reports, task, pool=compatible)
        result["context_aggregation"] = dict(
            status="compatible" if compatible else "stratified",
            reason=reason,
            conflicting_start_ids=conflicting,
            per_seed_outcomes=per_seed_outcomes,
            strata=strata,
        )
        summary[task] = result
    return summary
