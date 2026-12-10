"""Source qualification, frozen-policy placement and paired native evaluation for the study."""

from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import gc
import os
import uuid

import numpy as np
import torch

from .correction import ResidualCorrector, load_adapter
from .data import SOURCES, load_record, save_record
from .experiment import _json, _read, _record_digest, _sync_tree
from .native_backend import (
    AUTOMATIC_RECEIPT,
    AUTOMATIC_STUDY,
    CHECKS,
    NativeBackend,
    _check,
    _digest,
    _qualifications,
    _rng,
    _weights,
    file_sha256,
    load_placed_runtime,
    qualification_binding,
)
from .study import QualificationPending, _claim, source_plan, target_starts


class NativeStudyEngine(NativeBackend):
    def __init__(self, plan, binding, evidence, runtime):
        super().__init__(plan, binding, evidence, runtime)
        if plan.get("study_mode") == AUTOMATIC_STUDY:
            _check(
                evidence.get("kind") == AUTOMATIC_RECEIPT
                and evidence.get("independent_human_review") == "pending"
                and evidence.get("binding_sha256") == _digest(binding),
                "Autonomous fitting requires its measured source verification receipt",
            )
            self.qualifications = frozenset(
                {"scene_replay", "sampling_replay", "tracker_machine_checks"}
            )
        pipe = self.runtime.policy.pipe
        modules = (pipe.policy, pipe.vae, pipe.text.model, self.runtime.bridge.tracker)
        self.frozen = [(p, p._version) for m in modules for p in m.parameters()]
        self.inspect_frozen()

    def replay(self, record, adapter):
        if self.plan.get("study_mode") == AUTOMATIC_STUDY:
            _check(
                record.metadata.get("study_mode") == AUTOMATIC_STUDY
                and record.metadata.get("qualification_evidence") == self.evidence
                and record.metadata.get("tracker_proxy_validity")
                == "independent-human-review-pending",
                "Native replay requires the same source machine receipt and provisional readout",
            )
        return super().replay(record, adapter)

    def inspect_frozen(self):
        if any(
            p.requires_grad or p.grad is not None or p._version != version
            for p, version in self.frozen
        ):
            raise RuntimeError(
                "A frozen model parameter changed or received a gradient"
            )


def _zero_adapter(plan):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(plan["training_seed"])
        return ResidualCorrector(plan["feature_dim"], plan["width"]).to("cuda:0")


# A worker owns one sequential native engine in its process. Unit wrappers have independent replay identities.
_RUNTIME_CACHE = {}


def _asset_files(path):
    path = Path(path)
    files = (
        [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
    )
    if not files:
        raise FileNotFoundError(path)
    return [
        (str(f.resolve()), st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        for f in files
        for st in (f.stat(),)
    ]


def _placed_models(plan):
    b = plan["native_backend"]
    fields = (
        "checkpoint",
        "text_encoder",
        "vae_weights",
        "sim_config",
        "tracker_checkpoint",
    )
    keys = {k: _asset_files(b[k]) for k in fields}
    key = _digest(
        dict(
            files=keys,
            tracker_source=str(Path(b["tracker_source"]).resolve()),
            tracker_revision=plan["tracker_revision"],
            overrides=b.get("overrides", []),
            cuda_visible=os.getenv("CUDA_VISIBLE_DEVICES"),
            devices=torch.cuda.device_count(),
        )
    )
    if _RUNTIME_CACHE.get("key") != key:
        _RUNTIME_CACHE.clear()
        gc.collect()
        torch.cuda.empty_cache()
        assets = {k: _weights(b[k]) for k in fields}
        plan["backbone_id"] = assets["checkpoint"]
        runtime, execution = load_placed_runtime(plan, assets)
        _RUNTIME_CACHE.update(
            key=key, assets=assets, runtime=runtime, execution=execution
        )
    assets = _RUNTIME_CACHE["assets"]
    plan["backbone_id"] = assets["checkpoint"]
    runtime = copy(_RUNTIME_CACHE["runtime"])
    runtime.plan, runtime.b = plan, b
    runtime.bridge = copy(runtime.bridge)
    runtime.bridge.regime = plan["regime"]
    runtime.bridge.revision = 0
    runtime.bridge.expected_phase = b["forecast_phase"]
    return runtime, _RUNTIME_CACHE["execution"], assets


def _read_source_policy(plan, settings):
    path = Path(settings["evidence_dir"]) / plan["regime"] / "qualification-policy.json"
    if not path.is_file():
        return
    # Read once so that the digest identifies exactly the atomically published bytes we interpret.
    import hashlib
    import json

    content = path.read_bytes()
    policy = json.loads(content)
    source_tasks = set()
    eligible = set()
    for group in [*plan["batches"], plan["validation"]]:
        for start in group:
            eligible.add((start["task"], start["family_id"]))
            source_tasks.add(start["task"])
    scope = {(s["task"], s["family_id"]) for s in policy["source_starts"]}
    _check(
        policy["regime"] == plan["regime"]
        and scope <= eligible
        and {k for k, _ in scope} == source_tasks,
        "Qualification policy includes another regime, held-out family or missing source task",
    )
    settings.update(
        qualification_limits=policy["qualification_limits"],
        stock_reference_limits=policy.get("stock_reference_limits", {}),
        qualification_policy_sha256=hashlib.sha256(content).hexdigest(),
    )


def _acquisition(binding):
    return {
        k: v
        for k, v in binding.items()
        if k
        not in {
            "qualification_limits",
            "stock_reference_limits",
            "qualification_policy_sha256",
        }
    }


def _runtime_plan(config, regime, seed, directory):
    import json
    from .environments import OutcomeRules

    plan = source_plan(config, regime, seed)
    plan["study_mode"] = config.get("study_mode", "independently_reviewed")
    implementation = Path(__file__).parent
    b = dict(
        config["native_backend"],
        scene_scheme="source-v1",
        query_method="visible-preaction-center",
        scene_revision=file_sha256(implementation / "environments/transfer.py"),
        attempt_store=str(directory / "attempts"),
    )
    b["outcome_rules"] = vars(OutcomeRules(**b.get("outcome_rules", {})))
    b.setdefault("evidence_dir", str(directory.parent / "reviewed-source-evidence"))
    try:
        if config.get("study_mode") != AUTOMATIC_STUDY:
            _read_source_policy(plan, b)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        from .study import RegimeQualificationPending

        raise RegimeQualificationPending(
            f"Review the source qualification policy for {regime}: {exc}"
        ) from exc
    spec = json.loads((implementation / "tracker_spec.json").read_text())
    tracker = "cotracker3:" + _digest(
        dict(
            source=spec["source_commit"],
            weights=spec["checkpoint_sha256"],
            iterations=b["tracker_iterations"],
            support_grid=b["tracker_support_grid"],
            wrapper="prequery-float-v1",
        )
    )
    plan.update(
        native_backend=b,
        tracker_revision=tracker,
        source_id=f"praxis-source-v1-{regime}",
    )
    runtime, execution, assets = _placed_models(plan)
    plan["feature_dim"] = runtime.context["feature_dim"]
    binding = qualification_binding(
        plan, execution=execution, asset_hashes=assets, development=True
    )
    return plan, binding, runtime


def _tracker_diagnostics(runtime, record):
    """Measure coordinate and gradient response to perturbations of the observed source tile."""
    tracker = runtime.bridge.tracker
    a = record.arrays

    def rgb(frames):
        return (
            torch.as_tensor(frames, device="cuda:0").permute(0, 3, 1, 2).float() / 255.0
        )

    initial = rgb(a["history_exterior_rgb"])[-1]
    query = torch.as_tensor(
        a["query_xy_px"], device=initial.device, dtype=torch.float32
    )
    height, width = initial.shape[-2:]
    x, y = np.rint(a["query_xy_px"]).astype(int)
    # Keep the known target inside the image during controlled translations.
    dx = 6 if x < width // 2 else -6
    shifts = [(dx, 0), (2 * dx, 0)]
    translated = torch.stack(
        [torch.roll(initial, (dy, sx), (-2, -1)) for sx, dy in shifts]
    )
    centers = query + query.new_tensor(shifts)
    radius = 9
    # Add a second copy of the observed target patch while preserving the controlled translation.
    distractor = translated.clone()
    rows = slice(max(0, y - radius), min(height, y + radius + 1))
    cols = slice(max(0, x - radius), min(width, x + radius + 1))
    # Place the duplicate away from both the original and translated target.
    delta = width // 3 if x < width // 2 else -(width // 3)
    duplicate = slice(cols.start + delta, cols.stop + delta)
    distractor[:, :, rows, duplicate] = initial[:, rows, cols]
    blank = torch.full_like(translated, float(initial.mean()))
    report = {}
    for condition, frames in (
        ("translation", translated),
        ("distractor", distractor),
        ("disappearance", blank),
    ):
        frames = frames.detach().requires_grad_(True)
        positions = tracker(initial, frames, query)
        squared_error = (positions - centers).square().mean()
        (grad,) = torch.autograd.grad(squared_error, frames)
        norms = grad.detach().abs().flatten(1).sum(dim=1)
        _check(torch.isfinite(norms).all(), "Nonfinite source tracker gradient")
        report[condition] = dict(
            estimated_xy_px=positions.detach().cpu().tolist(),
            mean_error_to_translated_target_px=float(
                (positions.detach() - centers).norm(dim=1).mean()
            ),
            image_gradient_l1=norms.cpu().tolist(),
        )
    actual = rgb(a["forecast_rgb"]).requires_grad_(True)
    coords = tracker(initial, actual, query)
    visible = torch.as_tensor(a["executed_visible"], device=actual.device)
    report["native_forecast_xy_px"] = coords.detach().cpu().tolist()
    if visible.any():
        with torch.no_grad():
            executed = tracker(
                initial, rgb(a[record.metadata["forecast_phase"] + "_rgb"]), query
            )
            truth = torch.as_tensor(
                a["target_xy_px"], dtype=executed.dtype, device=executed.device
            )
            report["executed_visible_tracker_error_px"] = (
                (executed[visible] - truth[visible]).norm(dim=1).cpu().tolist()
            )

    if visible.any():
        truth = torch.as_tensor(
            a["target_xy_px"], device=actual.device, dtype=coords.dtype
        )
        discrepancy = (coords[visible] - truth[visible]).square().mean()
        (grad,) = torch.autograd.grad(discrepancy, actual)
        norms = grad.detach().abs().flatten(1).sum(dim=1)
        _check(torch.isfinite(norms).all(), "Nonfinite native forecast image gradient")
        report.update(
            native_visible_coordinate_mse_px2=float(discrepancy.detach()),
            native_image_gradient_l1=norms.cpu().tolist(),
        )
    report["query_xy_px"] = query.tolist()
    report["known_translation_xy_px"] = shifts
    report["duplicate_offset_x_px"] = delta
    report["blank_frame_value"] = float(initial.mean())
    return report


def _review_packet(root, record):
    from PIL import Image
    from .evaluation import _annotation_binding

    root.mkdir(parents=True, exist_ok=True)
    m, a = record.metadata, record.arrays
    target = root / m["attempt_id"]
    if target.exists():
        return
    with TemporaryDirectory(dir=root) as directory:
        stage = Path(directory) / "frames"
        stage.mkdir()
        Image.fromarray(a["history_exterior_rgb"][-1]).save(stage / "start.png")
        rows = []
        for i, tick in enumerate(a["forecast_tick"]):
            for name, frame in (
                ("imagined", a["forecast_rgb"][i]),
                ("executed", a[m["forecast_phase"] + "_rgb"][i]),
            ):
                Image.fromarray(frame).save(stage / f"{name}-{int(tick):03d}.png")
            rows.append(
                dict(
                    tick=int(tick),
                    imagined_status=None,
                    imagined_xy_px=None,
                    executed_visible=None,
                    executed_xy_px=None,
                )
            )
        _json(
            stage / "annotation-form.json",
            dict(
                binding=_annotation_binding(record),
                reader=None,
                instruction=m["instruction"],
                landmark=m["landmark"],
                query_xy_px=a["query_xy_px"].tolist(),
                frames=rows,
            ),
        )
        stage.rename(target)


def _adapter_gradient(runtime, record, adapter):
    from .correction import SceneTrajectory, source_balanced_loss

    with torch.enable_grad():
        output = runtime.bridge(record, adapter)
        scene = SceneTrajectory.from_record(record, output.predicted_xy_px)
        loss = source_balanced_loss(
            [scene], {"lift": "L", "push": "P"}[record.metadata["task"]]
        ).value
        norms = [
            float(g.detach().double().norm())
            for g in torch.autograd.grad(loss, adapter.parameters())
        ]
    _check(
        np.isfinite(norms).all(),
        "Nonfinite gradient through the frozen sampler, decoder and tracker",
    )
    return dict(
        initialization_seed=0, parameter_gradient_l2=norms, loss=float(loss.detach())
    )


def _audit_source(plan, runtime, binding, root, pause):
    """Capture genuine review material without assigning any phase or tracker a passing decision."""
    from .native_pilot import _gif

    root.mkdir(parents=True, exist_ok=True)
    capture_binding = _acquisition(binding)
    if not (root / "binding.json").exists():
        _json(root / "binding.json", capture_binding)
    _check(
        _read(root / "binding.json") == capture_binding,
        "Source audit execution identity changed",
    )
    adapter = _zero_adapter(dict(plan, training_seed=0))
    gradient_support = set()
    rows = []
    per_task = plan["native_backend"].get("source_audit_per_task", 16)
    _check(
        type(per_task) is int and per_task >= 1,
        "Choose a positive source audit allocation",
    )
    allocated = {}
    for group in plan["batches"]:
        for start in group:
            pool = allocated.setdefault(start["task"], [])
            if len(pool) < per_task and all(
                s["family_id"] != start["family_id"] for s in pool
            ):
                pool.append(start)
    _check(
        all(len(pool) == per_task for pool in allocated.values()),
        "Declare source_audit_per_task within the available source families for this study",
    )
    starts = [
        pool[i] for i in range(per_task) for pool in allocated.values() if len(pool) > i
    ]
    failed = []
    for start in starts:
        sample = root / start["family_id"]
        sample.mkdir(exist_ok=True)
        raw = sample / "raw"
        pause()
        if not raw.exists():
            attempt = uuid.uuid4().hex
            _json(
                sample / f"attempt-{attempt}.json",
                dict(start=start, attempt_id=attempt),
            )
            record = runtime.capture(
                start,
                attempt,
                None,
                0,
                "frozen",
                "train",
                {"phase": "pending-source-review", "tracker": "pending-source-review"},
            )
            save_record(raw, record)
            _sync_tree(raw)
            _sync_tree(sample)
        raw_record = load_record(raw)
        _check(
            all(
                raw_record.metadata.get(k) == v
                for k, v in dict(
                    start_id=start["start_id"],
                    task=start["task"],
                    family_id=start["family_id"],
                    sampling_seed=start["sampling_seed"],
                    split="train",
                    base_checkpoint=plan["backbone_id"],
                    tracker_revision=plan["tracker_revision"],
                    adapter_revision="frozen",
                ).items()
            )
            and raw_record.metadata["scene_snapshot"]["seed"] == start["scene_seed"],
            "Source audit start identity changed",
        )
        if raw_record.metadata["generation_status"] == "failed":
            failed_inputs_verified = False
            if plan.get("study_mode") == AUTOMATIC_STUDY:
                restored = runtime.audit_scene(raw)
                expected_rng = _rng(start["sampling_seed"])
                _check(
                    restored.metadata["scene_status"] == "complete"
                    and all(
                        np.array_equal(restored.arrays[k], v)
                        for k, v in expected_rng.items()
                    ),
                    "Failed source generation has unreproducible starting state",
                )
                failed_inputs_verified = True
            failed.append(
                dict(
                    start_id=start["start_id"],
                    attempt_id=raw_record.metadata["attempt_id"],
                    issue="policy-generation-failure",
                    task=start["task"],
                    family_id=start["family_id"],
                    failed_inputs_verified=failed_inputs_verified,
                    raw_sha256=_record_digest(raw),
                    reason=raw_record.metadata["failure_reason"],
                )
            )
            continue
        pause()
        receipt = sample / "measurements.json"
        if not receipt.exists():
            verified = runtime.audit_sampling(runtime.audit_scene(raw), adapter)
            _check(
                verified.metadata["sampling_status"] == "complete"
                and verified.metadata["scene_status"] == "complete",
                "Source qualification requires successful scene and sampling replays",
            )
            _gif(verified, sample / "forecast-and-execution.gif")
            _review_packet(root / "independent-source-readout", verified)
            diagnostics = _tracker_diagnostics(runtime, verified)
            visible = verified.arrays["executed_visible"]
            xy = verified.arrays["target_xy_px"][visible]
            xyz = verified.arrays["target_xyz"]
            displacement = float(np.linalg.norm(xy[-1] - xy[0])) if len(xy) else None
            adapter_probe = None
            if (
                plan.get("study_mode") == AUTOMATIC_STUDY
                and start["task"] not in gradient_support
                and visible.any()
            ):
                adapter_probe = _adapter_gradient(runtime, verified, adapter)
            _json(
                receipt,
                dict(
                    adapter_gradient_probe=adapter_probe,
                    task=start["task"],
                    family_id=start["family_id"],
                    attempt_id=verified.metadata["attempt_id"],
                    raw_sha256=_record_digest(raw),
                    scene_replay_exact=True,
                    sampling_replay_exact=True,
                    native_reference=verified.metadata["frozen_native_reference"],
                    tracker_diagnostics=diagnostics,
                    eligible_frames=int(visible.sum()),
                    total_frames=len(visible),
                    visible_native_displacement_px=displacement,
                    visible_native_path_length_px=float(
                        np.linalg.norm(np.diff(xy, axis=0), axis=-1).sum()
                    ),
                    native_xyz_range_m=np.ptp(xyz, axis=0).tolist(),
                    source_fixture_clean=verified.metadata["outcome"][
                        "source_fixture_clean"
                    ],
                    forecast_phase=verified.metadata["forecast_phase"],
                ),
            )
        data = _read(receipt)
        _check(
            data["raw_sha256"] == _record_digest(raw), "Source audit payload changed"
        )
        probe = data.get("adapter_gradient_probe")
        if probe and any(v > 0 for v in probe["parameter_gradient_l2"]):
            gradient_support.add(start["task"])
        if not data["source_fixture_clean"]:
            failed.append(
                dict(
                    start_id=start["start_id"],
                    attempt_id=data["attempt_id"],
                    issue="source-fixture-violation",
                    reason="Source qualification contacted or moved the drawer",
                )
            )
        rows.append(data)
    summary = root / "allocation.json"
    result = dict(
        source_audit_per_task=per_task,
        allocated=starts,
        measured=len(rows),
        issues=failed,
        attempts_reserved=sum(
            len(list((root / s["family_id"]).glob("attempt-*.json"))) for s in starts
        ),
    )
    if not summary.exists():
        _json(summary, result)
    _check(
        _read(summary) == result,
        "The source qualification allocation changed on recovery",
    )
    for row in rows:
        for name, limit in binding["stock_reference_limits"].items():
            if row["native_reference"][name] > limit:
                raise QualificationPending(
                    f"Stock comparison {name}={row['native_reference'][name]} "
                    f"exceeds the declared limit {limit} on {row['family_id']}."
                )
    blocking = [
        r
        for r in failed
        if plan.get("study_mode") != AUTOMATIC_STUDY
        or r["issue"] != "policy-generation-failure"
    ]
    if blocking:
        raise QualificationPending(
            f"Source qualification found {len(failed)} issues. Inspect {summary}."
        )
    return rows


def _validate_source_annotations(plan, binding, directory):
    """Recompute tracker-to-human center error against the source frames under review."""
    from .evaluation import _score_annotation

    tracker_spec = plan["native_backend"]["evidence"]["tracker"]
    tracker_path = Path(tracker_spec["path"])
    measurement = _read(tracker_path)["checks"]["annotation_agreement"][
        "measurement_file"
    ]
    measurement_path = tracker_path.parent / measurement["path"]
    limit = binding["qualification_limits"]["annotation_agreement"]
    _check(
        limit["metric"] == "mean_center_error_px" and limit["op"] == "le",
        "Set an upper source annotation-agreement bound on mean_center_error_px",
    )
    audit = directory.parent / "source-qualification" / _digest(_acquisition(binding))
    for reading in _read(measurement_path)["observations"]:
        family = reading["family_id"]
        sample = audit / family
        spec = reading.get("annotation_file")
        if not spec:
            raise QualificationPending(
                f"Supply the source annotation_file path and SHA-256 for {family} in {measurement_path}."
            )
        path = measurement_path.parent / spec["path"]
        _check(
            file_sha256(path) == spec["sha256"], "Source human annotation file changed"
        )
        labels = _read(path)
        raw = load_record(sample / "raw")
        _check(
            raw.metadata["family_id"] == family
            and raw.metadata["task"] == reading["task"],
            "Annotated source family differs from the measured execution",
        )
        _score_annotation(raw, labels)
        rows = [
            (i, row["imagined_xy_px"])
            for i, row in enumerate(labels["frames"])
            if row["imagined_status"] == "correct"
        ]
        _check(
            rows,
            "Source annotation agreement requires independently measurable target centers",
        )
        measured = _read(sample / "measurements.json")
        _check(
            measured["raw_sha256"] == _record_digest(sample / "raw"),
            "Annotated source record changed",
        )
        tracker = np.asarray(measured["tracker_diagnostics"]["native_forecast_xy_px"])
        errors = [np.linalg.norm(tracker[i] - center) for i, center in rows]
        value = float(np.mean(errors))
        _check(
            np.isclose(value, reading["mean_center_error_px"], rtol=0.0, atol=1e-6)
            and value <= limit["threshold"],
            "Source tracker-to-human center error differs or exceeds its bound",
        )


def _evidence(plan, binding, directory):
    b = plan["native_backend"]
    receipts = Path(
        b.get("evidence_dir", directory / "reviewed-source-evidence")
    ) / _digest(binding)
    evidence = dict(b.get("evidence", {}))
    for kind in CHECKS:
        path = receipts / f"{kind}.json"
        if path.is_file():
            evidence[kind] = dict(path=str(path.resolve()), sha256=file_sha256(path))
    b["evidence"] = evidence
    missing = [
        key
        for group in CHECKS.values()
        for key in group
        if key not in binding["qualification_limits"]
    ]
    if missing or set(CHECKS) - evidence.keys():
        raise QualificationPending(
            f"Declare source thresholds for {missing} and supply reviewed reports for "
            f"{sorted(set(CHECKS) - evidence.keys())} in {receipts}."
        )
    evidence = _qualifications(plan, binding)
    _validate_source_annotations(plan, binding, directory)
    return evidence


def _machine_verification(plan, binding, audit, rows):
    """Check measured source controls and publish an explicitly provisional training readout."""
    allocation = _read(audit / "allocation.json")
    declared = {(s["task"], s["family_id"]) for batch in plan["batches"] for s in batch}
    allocated = {(s["task"], s["family_id"]) for s in allocation["allocated"]}
    tasks = SOURCES[plan["regime"]]
    measured = {(r["task"], r["family_id"]) for r in rows}
    _check(
        allocated <= declared
        and all(plan["families"][f] == "train" for _, f in allocated),
        "Machine verification encountered an out-of-scope family",
    )
    _check(
        len(measured) == len(rows) and measured <= allocated,
        "Duplicate or unallocated source measurement",
    )
    failures = [
        r
        for r in allocation.get("issues", [])
        if r.get("issue") == "policy-generation-failure"
    ]
    failed_families = {(r["task"], r["family_id"]) for r in failures}
    _check(
        len(failed_families) == len(failures)
        and all(r.get("failed_inputs_verified") is True for r in failures)
        and failed_families == allocated - measured,
        "Source allocation has an unverified or missing execution",
    )
    per_task = binding["source_audit_per_task"]
    statistics = {}
    for task in sorted(tasks):
        trials = [r for r in rows if r["task"] == task]
        _check(
            sum(t == task for t, _ in allocated) == per_task and trials,
            f"Source qualification lacks the allocated {task} families or generated samples",
        )
        _check(
            all(
                r["scene_replay_exact"] is True
                and r["sampling_replay_exact"] is True
                and r["source_fixture_clean"] is True
                and r["forecast_phase"] == binding["forecast_phase"]
                for r in trials
            ),
            f"Source {task} replay, fixture or tick check failed",
        )
        checks = {}
        for condition in ("translation", "distractor", "disappearance"):
            gradients = [
                v
                for r in trials
                for v in r["tracker_diagnostics"][condition]["image_gradient_l1"]
            ]
            _check(
                gradients
                and np.isfinite(gradients).all()
                and min(gradients) >= 0
                and max(gradients) > 0,
                f"Source {task} {condition} produced no finite nonzero image gradient",
            )
            checks[condition + "_gradient_frames"] = sum(v > 0 for v in gradients)
        native_gradients = [
            v
            for r in trials
            for v in r["tracker_diagnostics"].get("native_image_gradient_l1", [])
        ]
        _check(
            native_gradients
            and np.isfinite(native_gradients).all()
            and max(native_gradients) > 0,
            f"Source {task} produced no finite nonzero native image gradient",
        )
        adapter_norms = [
            v
            for r in trials
            if r.get("adapter_gradient_probe")
            for v in r["adapter_gradient_probe"]["parameter_gradient_l2"]
        ]
        _check(
            adapter_norms
            and np.isfinite(adapter_norms).all()
            and max(adapter_norms) > 0,
            f"Source {task} produced no finite nonzero gradient for the adapter",
        )
        translation = [
            r["tracker_diagnostics"]["translation"][
                "mean_error_to_translated_target_px"
            ]
            for r in trials
        ]
        stationary = [
            np.linalg.norm(
                r["tracker_diagnostics"]["known_translation_xy_px"], axis=1
            ).mean()
            for r in trials
        ]
        _check(
            np.isfinite(translation).all()
            and np.mean(translation) < np.mean(stationary),
            f"Source {task} tracker did not outperform a stationary query on controlled translations",
        )
        checks.update(
            generated=len(trials),
            allocated=per_task,
            eligible_frames=sum(r["eligible_frames"] for r in trials),
            translation_mean_error_px=float(np.mean(translation)),
            stationary_query_mean_error_px=float(np.mean(stationary)),
            adapter_gradient_max_l2=max(adapter_norms),
        )
        statistics[task] = checks
    evidence = dict(
        kind=AUTOMATIC_RECEIPT,
        binding_sha256=_digest(binding),
        independent_human_review="pending",
        phase=f"declared-{binding['forecast_phase']}-ticks-structurally-verified",
        tracker="source-machine-controls-passed",
        semantics="frozen point-tracker proxy for the imagined object center",
        engineering_criteria=dict(
            scope="Allocated source training families only",
            replay="Exact native latent, action, camera RGB, command and physical scene replay",
            gradients="Finite nonzero image gradients in all tested conditions and a nonzero adapter gradient per source task",
            translation="Mean source error below stationary-query error on known translated input frames",
            phase="Native timestamps match the declared command phase; interpreting the imagined frame uses this convention",
        ),
        source_controls=statistics,
        allocation_sha256=file_sha256(audit / "allocation.json"),
        measurements={
            r["family_id"]: file_sha256(audit / r["family_id"] / "measurements.json")
            for r in rows
        },
    )
    receipt = audit / "machine-verification.json"
    if not receipt.exists():
        _json(receipt, evidence)
    _check(_read(receipt) == evidence, "Persisted source machine verification changed")
    return {
        k: evidence[k]
        for k in (
            "kind",
            "independent_human_review",
            "phase",
            "tracker",
            "binding_sha256",
        )
    } | {"receipt_sha256": file_sha256(receipt)}


def _qualify_runtime(plan, binding, runtime, directory, pause):
    from .study import RegimeQualificationPending, SharedSourceAuditBusy

    audit = directory.parent / "source-qualification" / _digest(_acquisition(binding))
    try:
        with _claim(audit / "development.lock") as acquired:
            if not acquired:
                raise SharedSourceAuditBusy(
                    f"Another worker is collecting source qualification in {audit}."
                )
            if plan.get("study_mode") == AUTOMATIC_STUDY:
                from .study import RegimeMachineCheckFailed

                try:
                    rows = _audit_source(plan, runtime, binding, audit, pause)
                    return _machine_verification(plan, binding, audit, rows)
                except (
                    KeyError,
                    ValueError,
                    QualificationPending,
                    RuntimeError,
                    OSError,
                ) as exc:
                    failures = audit / "machine-check-failures"
                    failures.mkdir(exist_ok=True)
                    path = failures / f"{uuid.uuid4().hex}.json"
                    _json(
                        path,
                        dict(
                            kind=AUTOMATIC_RECEIPT,
                            binding_sha256=_digest(binding),
                            regime=plan["regime"],
                            failure_type=type(exc).__name__,
                            reason=str(exc),
                        ),
                    )
                    raise RegimeMachineCheckFailed(
                        f"Source machine check failed. {path}: {exc}"
                    ) from exc
            _audit_source(plan, runtime, binding, audit, pause)
            request = audit / "qualification-bindings" / _digest(binding)
            request.mkdir(parents=True, exist_ok=True)
            if not (request / "binding.json").exists():
                _json(request / "binding.json", binding)
        try:
            return _evidence(plan, binding, directory)
        except (KeyError, TypeError, ValueError, OSError) as exc:
            raise QualificationPending(
                f"Source qualification evidence requires review: {exc}"
            ) from exc
    except QualificationPending as pending:
        from .study import RegimeMachineCheckFailed

        if isinstance(pending, (RegimeMachineCheckFailed, SharedSourceAuditBusy)):
            raise
        raise RegimeQualificationPending(
            f"Source frames and measured replay and tracker checks are in {audit}. {pending}"
        ) from None


def prepare_source(config, regime, seed, unit_dir, pause):
    directory = Path(unit_dir)
    pause()
    plan, binding, runtime = _runtime_plan(config, regime, seed, directory)
    previous = directory / "source" / "plan.json"
    if previous.is_file() and _read(previous)["plan"].get(
        "execution_qualification_sha256"
    ) != _digest(binding):
        raise QualificationPending(
            f"Resume the fitted source run at {previous} on its original qualified topology."
        )
    evidence = _qualify_runtime(plan, binding, runtime, directory, pause)
    plan["execution_qualification_sha256"] = _digest(binding)
    if plan.get("study_mode") == AUTOMATIC_STUDY:
        plan["source_machine_verification"] = evidence
    return plan, NativeStudyEngine(plan, binding, evidence, runtime)


def prepare_evaluation(config, source_plan, selection, unit_dir, pause):
    """Open audited source artifacts and the locked checkpoint before any paired target capture."""
    directory = Path(unit_dir)
    pause()
    plan, binding, runtime = _runtime_plan(
        config, source_plan["regime"], source_plan["training_seed"], directory
    )
    placement = directory / "paired-execution-binding.json"
    if placement.exists() and _read(placement) != binding:
        raise QualificationPending(
            f"Resume paired target collection on the execution topology recorded in {placement}."
        )
    evidence = _qualify_runtime(plan, binding, runtime, directory, pause)
    # Loading on another qualified topology is deliberate. The fit and test receipts retain both identities.
    for key in (
        "backbone_id",
        "tracker_revision",
        "feature_dim",
        "batches",
        "validation",
        "families",
    ):
        _check(source_plan[key] == plan[key], f"Locked source plan differs in {key}")
    engine = NativeStudyEngine(plan, binding, evidence, runtime)
    adapted, metadata, identity = load_adapter(
        selection["checkpoint_path"],
        backbone_id=plan["backbone_id"],
        regime=plan["regime"],
    )
    _check(
        identity == selection["adapter_identity"],
        "Selected adapter identity differs from checkpoint",
    )
    adapted.to(engine.device).eval()
    frozen = _zero_adapter(plan).eval()
    starts = target_starts(config)
    _check(
        all(plan["families"].get(s["family_id"]) == "test" for s in starts),
        "Undesignated held-out family",
    )
    if not placement.exists():
        _json(placement, binding)
    _drawer_controls(directory, config, starts, pause)

    def capture(start, arm, attempt_id):
        _check(
            start in starts and arm in {"frozen", "adapted"},
            "Undesignated evaluation start or arm",
        )
        adapter, revision, name = (
            (frozen, 0, "frozen")
            if arm == "frozen"
            else (adapted, metadata["revision"], identity)
        )
        engine.set_revision(revision)
        if engine._slot(attempt_id).exists():
            record = engine.recover(attempt_id, start, adapter, revision, name, "test")
            if record is None:
                raise RuntimeError(
                    f"Unconfirmed test capture {attempt_id}; retry the paired start"
                )
        else:
            record = engine.collect(start, attempt_id, adapter, revision, name, "test")
        engine.inspect_frozen()
        return record

    readout = config["native_backend"].get("evaluation_readout")
    return (
        starts,
        capture,
        readout if readout and (Path(readout) / "manifest.json").is_file() else None,
    )


def _drawer_case(env, name):
    """Exercise the declared physical outcome with one scripted 21-command interval."""
    env.restore()
    contact_block = False
    commands = list(env.scripted_chunk(positive=name != "miss"))
    start = env.staged_pinch.copy()
    for i, (pose, grip) in enumerate(commands, start=1):
        t = i / len(commands)
        if name in ("hold", "short_pull", "reclose"):
            advance = np.clip((t - 0.56) / 0.44, 0, 1)
            pose = pose.copy()
            pose[0] += 0.09 * advance
            if name == "short_pull":
                pose[0] -= 0.025 * advance
            if name == "reclose":
                pose[0] -= 0.085 * (
                    np.clip((t - 0.38) / 0.30, 0, 1) - np.clip((t - 0.70) / 0.30, 0, 1)
                )
        if name == "wrong_block":
            nearest = min(
                env.block_geoms,
                key=lambda j: np.linalg.norm(start - env.data.geom_xpos[j]),
            )
            if i == 1:
                block = env.data.geom_xpos[nearest].copy()
            pinch = start + (block - start) * min(1.0, t / 0.85)
            # Transfer above the scene, then descend into contact with the unrelated block.
            pinch[2] += 0.10 * np.sin(np.pi * min(1.0, t / 0.85))
            pose, grip = env._row(pinch), float(t > 0.85)
        obs = env.step(pose, grip)
        contact_block |= any(
            set(pair) & env.block_geoms and set(pair) & env.robot_geoms
            for pair in obs["contact_geom_pairs"]
        )
    outcome = env.finish()
    peak = outcome["max_extension_m"]
    expected = name == "positive"
    exercised = {
        "positive": peak > env.rules.drawer_extension and outcome["robot_contact"],
        "miss": not outcome["robot_contact"],
        "hold": outcome["robot_contact"] and peak < env.rules.drawer_extension,
        "short_pull": outcome["robot_contact"]
        and 0.005 < peak < env.rules.drawer_extension,
        "reclose": peak > env.rules.drawer_extension
        and outcome["extension_m"] < env.rules.drawer_extension,
        "wrong_block": bool(contact_block),
    }[name]
    return dict(
        case=name,
        passed=bool(exercised and outcome["success"] == expected),
        touched_block=bool(contact_block),
        outcome=outcome,
    )


def _drawer_controls(directory, config, starts, pause):
    from .environments import TransferEnv
    from .environments.transfer import OutcomeRules

    rules = OutcomeRules(**config["native_backend"].get("outcome_rules", {}))
    seeds = config["native_backend"].get("drawer_control_seeds", [0, 1])
    targets = {s["scene_seed"] for s in starts if s["task"] == "drawer"}
    _check(
        isinstance(seeds, list)
        and len(set(seeds)) >= 2
        and all(type(s) is int and s >= 0 for s in seeds)
        and not set(seeds) & targets,
        "Declare separate development drawer resets before evaluation",
    )
    config_id = _digest(
        dict(
            seeds=seeds,
            fixture=config["native_backend"]["fixture_variant"],
            rules=vars(rules),
            controller=file_sha256(__file__),
            scene=file_sha256(Path(__file__).parent / "environments/transfer.py"),
        )
    )
    root = directory / "drawer-measurement-controls" / config_id
    root.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        pause()
        path = root / f"{seed}.json"
        if not path.exists():
            env = TransferEnv(
                "drawer",
                seed,
                render=True,
                rules=rules,
                fixture_variant=config["native_backend"]["fixture_variant"],
            )
            try:
                staged = env.observe()
                rows = [
                    _drawer_case(env, case)
                    for case in (
                        "positive",
                        "miss",
                        "hold",
                        "short_pull",
                        "reclose",
                        "wrong_block",
                    )
                ]
                _json(
                    path,
                    dict(
                        seed=seed,
                        rules=vars(env.rules),
                        start_visible=bool(staged["executed_visible"]),
                        cases=rows,
                    ),
                )
            finally:
                env.close()
        report = _read(path)
        if not report["start_visible"] or not all(r["passed"] for r in report["cases"]):
            raise QualificationPending(
                f"Drawer control or staged visibility failed on development reset {seed}: {path}"
            )
