"""Persistent source-only allocation, collection, updating and checkpoint selection."""
from contextlib import contextmanager
from dataclasses import replace
import fcntl
import hashlib
import json
from math import fsum
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile, TemporaryDirectory
import uuid

import numpy as np
import torch

from .correction import ResidualCorrector, SceneTrajectory, load_adapter, save_adapter, source_balanced_loss
from .correction.training import ReplayOutput, _match, ReplayTolerances, train_fresh_batch
from .data import (Record, SOURCES, load_record, save_record, select_source_checkpoint,
                   validate_cohort, validate_record)


class InsufficientValidationSupport(Exception):
    """The frozen validation starts do not support the designated position comparison."""


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _json(path, value):
    with NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
            os.link(tmp, path)
            fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            tmp.unlink(missing_ok=True)


def _read(path):
    return json.loads(path.read_text())


def check_plan(plan):
    regime = plan["regime"]
    _require(regime in SOURCES, "Declare regime L, P or LP")
    for key in ("backbone_id", "source_id", "tracker_revision"):
        _require(isinstance(plan[key], str) and plan[key].strip(), f"Declare {key}")
    for key in ("feature_dim", "width", "train_attempts", "validation_starts"):
        _require(type(plan[key]) is int and plan[key] > 0, f"Declare positive {key}")
    _require(type(plan["training_seed"]) is int and plan["training_seed"] >= 0, "Invalid training_seed")
    _require(plan["optimizer"]["name"] == "AdamW", "This driver implements AdamW")
    for key in ("lr", "weight_decay"):
        value = plan["optimizer"][key]
        _require(isinstance(value, (int, float)) and np.isfinite(value) and value >= 0,
                 f"Invalid optimizer {key}")
    _require(plan["optimizer"]["lr"] > 0, "Declare positive learning rate")
    batches, validation, schedule = plan["batches"], plan["validation"], plan["validate_after"]
    _require(batches and schedule and schedule == sorted(set(schedule)) and
             all(type(i) is int and 0 <= i <= len(batches) for i in schedule),
             "Declare unique ascending validation batch boundaries")
    families, starts = plan["families"], set()
    for split, groups in (("train", batches), ("validation", [validation])):
        for group in groups:
            counts = {task: 0 for task in SOURCES[regime]}
            for start in group:
                for key in ("start_id", "family_id"):
                    _require(isinstance(start[key], str) and start[key], f"Invalid {key}")
                _require(start["start_id"] not in starts, "Start IDs must be unique across allocations")
                starts.add(start["start_id"])
                _require(families.get(start["family_id"]) == split, "Scene-family split mismatch")
                _require(start["task"] in counts, "Held-out task in source allocation")
                for key in ("scene_seed", "sampling_seed"):
                    _require(type(start[key]) is int and start[key] >= 0, f"Declare nonnegative {key}")
                counts[start["task"]] += 1
            _require(all(counts.values()), "Each group needs every source task")
            if split == "train":
                _require(len(set(counts.values())) == 1, "Joint training allocation must balance sources")
    _require(sum(map(len, batches)) == plan["train_attempts"] and len(validation) == plan["validation_starts"],
             "Declared counts differ from allocated starts")
    # The seeded TransferEnv deterministically chooses geometry from task and scene seed.
    owners = {}
    for group in [*batches, validation]:
        for s in group:
            key = (s["task"], s["scene_seed"])
            _require(owners.setdefault(key, s["family_id"]) == s["family_id"],
                     "One seeded scene has multiple family IDs")
    return plan


@contextmanager
def _lock(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / "run.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def _optimizer(plan, adapter):
    opts = dict(plan["optimizer"])
    del opts["name"]
    return torch.optim.AdamW(adapter.parameters(), **opts)


def _sync_tree(path):
    for child in path.iterdir():
        if child.is_file():
            with child.open("rb") as stream:
                os.fsync(stream.fileno())
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _publish(stage, destination, hook):
    _sync_tree(stage)
    hook("before_publish", destination.name)
    stage.rename(destination)
    fd = os.open(destination.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    hook("after_publish", destination.name)


def _record_for(base, index, start, backend, plan, adapter, revision, identity, split, pause):
    slot = base / str(index)
    slot.mkdir(parents=True, exist_ok=True)
    saved = slot / "record"
    number = 0
    while (slot / f"unconfirmed-{number}.json").exists():
        number += 1
    ticket = slot / ("ticket.json" if number == 0 else f"replacement-{number}.json")
    if saved.is_dir():
        record = load_record(saved, require_replay=True)
    else:
        pause()
        if ticket.exists():
            attempt = _read(ticket)["attempt_id"]
            record = backend.recover(attempt, start, adapter, revision, identity, split)
            if record is None:
                if plan.get("interrupted_attempts") != "replace_and_disclose":
                    raise RuntimeError(f"Unresolved collection attempt {attempt}; recover the original execution")
                _json(slot / f"unconfirmed-{number}.json",
                      dict(attempt_id=attempt, start_id=start["start_id"], split=split, revision=identity,
                           reason="No durable execution record on recovery", physical_execution="unknown"))
                ticket = slot / f"replacement-{number+1}.json"
        else:
            record = None
        if record is None:
            pause()
            attempt = uuid.uuid4().hex
            _json(ticket, {"attempt_id": attempt})
            _sync_tree(slot)
            record = backend.collect(start, attempt, adapter, revision, identity, split)
        # Retain returned evidence, including rejected source attempts, for audit.
        save_record(saved, record)
        _sync_tree(saved)
        _sync_tree(slot)
    expected = dict(start_id=start["start_id"], family_id=start["family_id"], task=start["task"],
                    sampling_seed=start["sampling_seed"], attempt_id=_read(ticket)["attempt_id"],
                    adapter_revision=identity, split=split, base_checkpoint=plan["backbone_id"],
                    tracker_revision=plan["tracker_revision"])
    _require(all(record.metadata.get(k) == v for k, v in expected.items()),
             "Collected record has stale revision or differs from allocated identity")
    _require(record.metadata.get("scene_snapshot", {}).get("seed") == start["scene_seed"],
             "Collected scene seed differs from plan")
    if hasattr(backend, "verify_saved"):
        backend.verify_saved(saved, expected["attempt_id"])
    validate_cohort([record], plan["families"], regime=plan["regime"], split=split)
    return record


def _validation_loss(record, backend, adapter, tolerance, reference=None):
    if reference is not None:
        visible = record.arrays["executed_visible"]
        if (record.metadata["generation_status"] == "failed" or len(visible) != len(reference)
                or not reference.any() or not visible[reference].all()):
            return None
    if record.metadata["generation_status"] == "failed":
        return 0.
    with torch.no_grad():
        replay = backend.replay(record, adapter)
        _match(record, replay, tolerance)
        scene = SceneTrajectory.from_record(record, replay.predicted_xy_px)
        if reference is not None:
            scene = replace(scene, executed_visible=torch.as_tensor(reference, device=scene.executed_visible.device))
        return float(source_balanced_loss([scene], {"lift": "L", "push": "P"}[record.metadata["task"]]).value)


def _record_digest(path):
    digest = hashlib.sha256()
    for name in ("metadata.json", "arrays.npz"):
        with (path / name).open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def _observations(base, count, curve):
    by_task = {}
    losses = {}
    for index in range(count):
        slot = base / str(index)
        record = load_record(slot / "record", require_replay=True)
        score = _read(slot / "loss.json")
        _require(score["attempt_id"] == record.metadata["attempt_id"], "Validation loss has incorrect attempt ID")
        _require(score["record_digest"] == _record_digest(slot / "record"), "Validation record changed after scoring")
        task = record.metadata["task"]
        metric = by_task.setdefault(task, dict(attempts=0, failed_generations=0, empty_supervision=0,
                                               visible_frames=0, successes=0))
        visible = int(record.arrays["executed_visible"].sum())
        metric["attempts"] += 1
        metric["visible_frames"] += visible
        metric["failed_generations"] += int(record.metadata["generation_status"] == "failed")
        metric["empty_supervision"] += int(visible == 0)
        metric["successes"] += int(record.metadata["success"])
        losses.setdefault(task, []).append(score["loss"])
        yield record, score["loss"]
    for task, values in losses.items():
        by_task[task]["unsupported_starts"] = sum(v is None for v in values)
        by_task[task]["mean_loss"] = fsum(values) / len(values) if all(v is not None for v in values) else None
    eligible = all(t["mean_loss"] is not None for t in by_task.values())
    curve.update(tasks=by_task, eligible=eligible, source_validation_loss=(
        fsum(t["mean_loss"] for t in by_task.values()) / len(by_task) if eligible else None))


def run_experiment(plan, root, backend, *, hook=lambda phase, name: None, pause=lambda: None):
    """Run one declared regime and training seed. The backend owns record qualification."""
    check_plan(plan)
    if not backend.synthetic:
        tracker_check = "tracker_machine_checks" if plan.get("study_mode") == "autonomous_initial" else "tracker_validation"
        required = {"scene_replay", "sampling_replay", tracker_check}
        _require(required <= set(backend.qualifications), "Native backend needs verified scene, sampler and tracker")
    _require(backend.source_id == plan["source_id"], "Backend source ID differs from plan")
    root = Path(root)
    identity_config = dict(plan=plan, synthetic=backend.synthetic)
    with _lock(root):
        manifest = root / "plan.json"
        if manifest.exists():
            _require(_read(manifest) == identity_config, "Resume requires the identical plan and backend kind")
        else:
            _json(manifest, identity_config)
        versions = root / "publications"
        versions.mkdir(exist_ok=True)
        for abandoned in versions.glob(".transaction-*"):
            shutil.rmtree(abandoned)
        provenance = dict(regime=plan["regime"], backbone_id=plan["backbone_id"])
        tolerance = ReplayTolerances(**plan.get("replay_tolerances", {}))
        initial = versions / "000000"
        if not initial.exists():
            with TemporaryDirectory(dir=versions, prefix=".transaction-") as tmp, torch.random.fork_rng(devices=[]):
                stage = Path(tmp) / "bundle"
                stage.mkdir()
                torch.manual_seed(plan["training_seed"])
                adapter = ResidualCorrector(plan["feature_dim"], plan["width"])
                identity = save_adapter(stage / "adapter.pt", adapter, revision=0, **provenance)
                torch.save(_optimizer(plan, adapter).state_dict(), stage / "optimizer.pt")
                _json(stage / "state.json", dict(revision=0, identity=identity, updated=False, executions=0))
                _publish(stage, initial, hook)
        candidates = {}
        validation_curve = {}
        common_support = plan.get("validation_support") == "frozen_visible_timestamps"
        reference_masks = {}
        if common_support:
            _require(0 in plan["validate_after"], "Frozen-support comparison needs a boundary-zero validation")
        seen_revisions = set()
        for boundary in range(len(plan["batches"]) + 1):
            pause()
            publication = versions / f"{boundary:06d}"
            state = _read(publication / "state.json")
            adapter, metadata, identity = load_adapter(publication / "adapter.pt", **provenance)
            revision = metadata["revision"]
            _require((revision, identity) == (state["revision"], state["identity"]), "Publication identity mismatch")
            adapter.to(backend.device)
            backend.set_revision(revision)
            if boundary in plan["validate_after"] and identity not in seen_revisions:
                seen_revisions.add(identity)
                base = root / "validation" / f"{boundary:06d}"
                eligible = True
                for index, start in enumerate(plan["validation"]):
                    record = _record_for(base, index, start, backend, plan, adapter, revision, identity, "validation", pause)
                    if common_support and boundary == 0:
                        reference_masks[index] = record.arrays["executed_visible"].copy()
                    score_file = base / str(index) / "loss.json"
                    if not score_file.exists():
                        pause()
                        score = _validation_loss(record, backend, adapter, tolerance, reference_masks.get(index))
                        _json(score_file, dict(attempt_id=record.metadata["attempt_id"], loss=score,
                                               record_digest=_record_digest(base / str(index) / "record")))
                    if _read(score_file)["loss"] is None:
                        eligible = False
                curve = dict(boundary=boundary, adapter_identity=identity,
                             train_attempts=sum(len(b) for b in plan["batches"][:boundary]))
                validation_curve[boundary] = curve
                observations = _observations(base, len(plan["validation"]), curve)
                if eligible:
                    candidates[boundary] = (identity, observations)
                else:
                    for _ in observations:
                        pass
                    if boundary == 0:
                        path = root / "unsupported-validation.json"
                        if not path.exists():
                            _json(path, curve)
                        raise InsufficientValidationSupport(
                            f"Frozen validation requires measurable target positions on every designated start. See {path}")

            if boundary == len(plan["batches"]):
                break
            next_pub = versions / f"{boundary+1:06d}"
            if next_pub.exists():
                continue
            base = root / "train" / f"{boundary+1:06d}"
            records = [_record_for(base, i, s, backend, plan, adapter, revision, identity, "train", pause)
                       for i, s in enumerate(plan["batches"][boundary])]
            pause()
            optimizer = _optimizer(plan, adapter)
            optimizer.load_state_dict(torch.load(publication / "optimizer.pt", map_location=backend.device,
                                                 weights_only=True))
            with TemporaryDirectory(dir=versions, prefix=".transaction-") as tmp:
                stage = Path(tmp) / "bundle"
                stage.mkdir()
                ledger = stage / "consumed.sqlite"
                if (publication / ledger.name).exists():
                    shutil.copyfile(publication / ledger.name, ledger)
                before = {name: p.detach().cpu().clone() for name, p in adapter.named_parameters()}
                if hasattr(backend, "inspect_frozen"):
                    backend.inspect_frozen()
                result = train_fresh_batch(adapter=adapter, optimizer=optimizer, records=records,
                                           assignments=plan["families"], revision=revision, **provenance,
                                           ledger=ledger, checkpoint=stage / "adapter.pt", replay=backend.replay,
                                           tolerances=tolerance)
                if hasattr(backend, "inspect_frozen"):
                    backend.inspect_frozen()
                if not result.updated:
                    shutil.copyfile(publication / "adapter.pt", stage / "adapter.pt")
                torch.save(optimizer.state_dict(), stage / "optimizer.pt")
                _json(stage / "state.json", dict(revision=result.revision, identity=result.adapter_identity,
                      updated=result.updated, executions=result.executions, visible_frames=result.visible_frames,
                      loss=result.loss, attempts=[r.metadata["attempt_id"] for r in records],
                      adapter_gradient_l2={name: float(p.grad.detach().double().norm()) if p.grad is not None else None
                                           for name, p in adapter.named_parameters()},
                      adapter_max_abs_change=max(float((p.detach().cpu()-before[name]).abs().max())
                                                 for name, p in adapter.named_parameters()),
                      frozen_parameters_checked=hasattr(backend, "inspect_frozen")))
                _publish(stage, next_pub, hook)
        chosen, loss = select_source_checkpoint(candidates, plan["families"], regime=plan["regime"],
                                                 allocated_start_ids=[s["start_id"] for s in plan["validation"]])
        curve_path = root / "source-validation.json"
        curve_data = [validation_curve[i] for i in sorted(validation_curve)]
        if not curve_path.exists():
            _json(curve_path, curve_data)
        _require(_read(curve_path) == curve_data, "Previously published source validation curve differs")
        exposure = {}
        for split in ("train", "validation"):
            store = root / split
            confirmed = sum(1 for _ in store.glob("*/*/record"))
            unknown = [_read(path) for path in sorted(store.glob("*/*/unconfirmed-*.json"))]
            exposure[split] = dict(confirmed_attempts=confirmed, unconfirmed_attempts=unknown,
                                   attempt_count_bounds=[confirmed, confirmed + len(unknown)])
        selection = dict(boundary=chosen, adapter_identity=candidates[chosen][0], source_validation_loss=loss,
                         source_exposure=exposure,
                         checkpoint=str(Path("publications") / f"{chosen:06d}" / "adapter.pt"),
                         synthetic=backend.synthetic)
        final = root / "selection.json"
        if not final.exists():
            _json(final, selection)
        _require(_read(final) == selection, "Previously published selection differs from reevaluation")
        return selection


class SyntheticBackend:
    """Deterministic CPU arithmetic fixture for the driver and publication protocol."""
    synthetic = True
    device = "cpu"
    source_id = "synthetic-arithmetic-v1"

    def __init__(self, plan):
        self.plan = plan

    def set_revision(self, revision):
        self.revision = revision

    def _output(self, seed, adapter):
        values = torch.linspace(0.1, 0.9, adapter.down.in_features).reshape(1, 1, -1)
        token = adapter(values + (seed % 7) / 10, torch.ones((1, 1), dtype=torch.bool))
        pos = token[0, :, 0:1].repeat(1, 2)
        pose = pos.detach()[:, :1].repeat(1, 12)
        image = torch.full((1, 4, 4, 3), seed % 255, dtype=torch.uint8)
        return ReplayOutput(image, pose, torch.zeros(1), pos)

    def collect(self, start, attempt_id, adapter, revision, identity, split):
        seed = start["sampling_seed"]
        output = self._output(seed, adapter)
        m = dict(start, schema_version=1, attempt_id=attempt_id, split=split, instruction="Synthetic coordinate",
                 target_id="point", query_target_id="point", label_target_id="point", landmark="point",
                 camera_id="synthetic", calibration_id="synthetic", base_checkpoint=self.plan["backbone_id"],
                 adapter_revision=identity, tracker_revision=self.plan["tracker_revision"],
                 preprocessing_revision="synthetic-v1", scene_revision="synthetic-v1",
                 visibility_rule="synthetic declared mask", forecast_phase="pre", hz=1, goal_distance=1,
                 success=False, termination_reason="synthetic row", failure_reason="synthetic outcome",
                 image_hw=[4, 4], native_horizon=1, generation_status="generated",
                 sampler_settings={"source": self.source_id}, scene_snapshot={"seed":start["scene_seed"]},
                 scene_status="complete", scene_state_format="synthetic-v1", scene_state_fields=["scene_seed"],
                 sampling_status="complete", sampling_state_format="synthetic-v1", sampling_state_fields=["sampling_key"])
        image = output.forecast_rgb.numpy()
        a = dict(forecast_rgb=image, pre_rgb=image.copy(), post_rgb=image.copy(), history_exterior_rgb=image.copy(),
                 history_wrist_rgb=image.copy(), command_pose=output.command_pose.numpy(), command_grip=np.zeros(1),
                 history_pose=np.zeros((1, 7)), history_grip=np.zeros(1), query_xy_px=np.ones(2),
                 history_tick=np.array([0]), command_tick=np.array([0]), forecast_tick=np.array([0]),
                 pre_tick=np.array([0]), post_tick=np.array([1]), executed_row=np.array([0]),
                 contact=np.array([False]), executed_visible=np.array([not start.get("synthetic_empty", False)]),
                 target_xy_px=np.array([[2.,2.]]), target_xyz=np.array([[2.,2.,1.]]), world_to_pixel=np.eye(3,4),
                 scene_seed=np.array([start["scene_seed"]]), sampling_key=np.array([seed]))
        return validate_record(Record(m, a), require_replay=True)

    def recover(self, attempt_id, start, adapter, revision, identity, split):
        return self.collect(start, attempt_id, adapter, revision, identity, split)

    def replay(self, record, adapter):
        return self._output(record.metadata["sampling_seed"], adapter)


def synthetic_plan():
    """Return an explicitly synthetic allocation for the CLI smoke run."""
    tasks = ("lift", "push")
    def starts(split, n):
        return [dict(task=task, family_id=f"{split}-{task}-{n}", start_id=f"{split}-{task}-{n}-s0",
                     scene_seed=n, sampling_seed=n, synthetic_empty=split=="train" and n==1) for task in tasks]
    batches = [starts("train", n) for n in (0, 1, 2)]
    val = starts("validation", 3)
    families = {s["family_id"]: "train" for group in batches for s in group}
    families.update({s["family_id"]: "validation" for s in val})
    return dict(regime="LP", backbone_id="synthetic-backbone", source_id=SyntheticBackend.source_id,
                tracker_revision="synthetic-readout", training_seed=0, feature_dim=4, width=3,
                optimizer=dict(name="AdamW", lr=0.01, weight_decay=0.01),
                batches=batches, validation=val, families=families, train_attempts=6,
                validation_starts=2, validate_after=[0,1,2,3])
