"""One on-policy adapter update from a fresh, replay-verified source batch."""

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from math import fsum, isfinite
from pathlib import Path

import torch
from torch import Tensor

from nndl_research.data import SOURCES, claim_training_batch, validate_cohort
from .checkpoint import adapter_identity, save_adapter
from .loss import SceneTrajectory, source_balanced_loss, whole_frame_rgb_loss
from .gradient_trace import report


@dataclass(frozen=True)
class ReplayOutput:
    forecast_rgb: Tensor
    command_pose: Tensor
    command_grip: Tensor
    predicted_xy_px: Tensor
    forecast_wrist_rgb: Tensor | None = None


@dataclass(frozen=True)
class ReplayTolerances:
    """Absolute bounds in RGB code values, native pose entries and grip units."""
    forecast_rgb: float = 0.0
    command_pose: float = 0.0
    command_grip: float = 0.0

    def __post_init__(self):
        if any(not isfinite(x) or x < 0 for x in vars(self).values()):
            raise ValueError("absolute replay tolerances must be finite and nonnegative")


@dataclass(frozen=True)
class UpdateResult:
    executions: int
    visible_frames: int
    loss: float
    updated: bool
    revision: int
    adapter_identity: str
    objective: str = "trajectory"


def _match(record, output, tolerances):
    checks = dict(vars(tolerances))
    if "forecast_wrist_rgb" in record.arrays:
        if output.forecast_wrist_rgb is None:
            raise ValueError("supply the recorded wrist forecast for replay verification")
        checks["forecast_wrist_rgb"] = tolerances.forecast_rgb
    for field, atol in checks.items():
        actual = torch.as_tensor(getattr(output, field)).detach().cpu()
        expected = torch.from_numpy(record.arrays[field])
        if actual.shape != expected.shape:
            raise ValueError(f"replay shape mismatch for {field}")
        if field in {"forecast_rgb", "forecast_wrist_rgb"} and actual.dtype != torch.uint8:
            raise TypeError("supply comparison RGB in uint8 code values")
        if torch.equal(actual, expected):
            continue
        difference = (actual.double() - expected.double()).abs().max().item()
        if not difference <= atol:
            raise ValueError(f"replay mismatch for {field}: max absolute error {difference:g}")


def scaled_gradients(value, params, loss_scale):
    """Preserve small derivatives in the native FP16 decoder and unscale before Adam."""
    if not isfinite(loss_scale) or loss_scale < 1:
        raise ValueError("Loss scale must be finite and at least one")
    raw = torch.autograd.grad(value * loss_scale, params)
    return tuple(g / loss_scale for g in raw)


def train_fresh_batch(*, adapter, optimizer, records, assignments, regime, revision,
                      backbone_id, ledger, checkpoint, replay, tolerances=ReplayTolerances(),
                      diagnostic_forecast=None, loss_scale=1.0):
    """Replay each generated record using replay(record, adapter), then consume the allocation."""
    records = validate_cohort(records, assignments, regime=regime, split="train")
    if not records:
        raise ValueError("empty source allocation")
    identity = adapter_identity(adapter, regime=regime, revision=revision, backbone_id=backbone_id)
    collection_id = records[0].metadata["adapter_revision"]
    if collection_id == "frozen":
        if revision != 0 or any(torch.count_nonzero(p).item() for p in adapter.up.parameters()):
            raise ValueError("frozen collection requires the initial zero-output adapter")
    elif collection_id != identity:
        raise ValueError("stale adapter revision")
    if any(r.metadata["adapter_revision"] != collection_id or
           r.metadata["base_checkpoint"] != backbone_id for r in records):
        raise ValueError("source records differ in adapter or backbone identity")
    params = tuple(adapter.parameters())
    optimized = [p for group in optimizer.param_groups for p in group["params"]]
    if len(optimized) != len(params) or {id(p) for p in optimized} != {id(p) for p in params}:
        raise ValueError("the optimizer must own exactly the adapter parameters")
    task_counts = Counter(r.metadata["task"] for r in records)
    if set(task_counts) != SOURCES[regime] or len(set(task_counts.values())) != 1:
        raise ValueError("allocate the same positive number of scenes to each source")
    gradients = [torch.zeros_like(p) for p in params]
    values = []
    visible_frames = 0
    for record in records:
        task = record.metadata["task"]
        if record.metadata["generation_status"] == "failed":
            positions = params[0].new_empty((0, 2))
        else:
            output = replay(record, adapter)
            _match(record, output, tolerances)
            positions = output.predicted_xy_px
            if positions.device != params[0].device:
                raise ValueError("place tracker coordinates on the adapter device")
            del output
        scene = SceneTrajectory.from_record(record, positions)
        part = source_balanced_loss([scene], {"lift": "L", "push": "P"}[task])
        weight = 1.0 / (len(task_counts) * task_counts[task])
        values.append(float(part.value.detach()) * weight)
        visible_frames += part.visible_frames
        if part.visible_frames:
            # The CUDA replay graph of one native scene can occupy most of a device.
            for (name, _), accumulated, grad in zip(adapter.named_parameters(), gradients,
                    scaled_gradients(part.value, params, loss_scale), strict=True):
                report(name, grad, task=task, visible=part.visible_frames,
                       loss=float(part.value.detach()), objective="trajectory")
                accumulated.add_(grad, alpha=weight)
        del scene, part, positions
    objective = "trajectory"
    if visible_frames and diagnostic_forecast is not None and not any(g.count_nonzero() for g in gradients):
        # No step or ledger entry has occurred. This separate engineering control
        # checks the video path without propagating through the tracker.
        if any(r.metadata["generation_status"] == "failed" for r in records):
            raise RuntimeError("RGB control requires every recorded forecast")
        objective = "rgb_control_after_zero_trajectory_gradient"
        print("Zero trajectory gradient. Testing the separate RGB control.", flush=True)
        values.clear()
        for record in records:
            task = record.metadata["task"]
            rgb = diagnostic_forecast(record, adapter).exterior
            part = whole_frame_rgb_loss([(record, rgb)], {"lift":"L", "push":"P"}[task])
            weight = 1.0 / (len(task_counts) * task_counts[task])
            values.append(float(part.value.detach()) * weight)
            for (name, _), accumulated, grad in zip(adapter.named_parameters(), gradients,
                    scaled_gradients(part.value, params, loss_scale), strict=True):
                report(name, grad, task=task, aligned=part.aligned_frames,
                       loss=float(part.value.detach()), objective=objective)
                accumulated.add_(grad, alpha=weight)
            del part, rgb
    value = fsum(values)
    if not isfinite(value):
        raise ValueError("nonfinite source loss")
    if visible_frames:
        if Path(checkpoint).exists():
            raise FileExistsError(checkpoint)
        if not Path(checkpoint).parent.is_dir():
            raise FileNotFoundError(Path(checkpoint).parent)
        if any(not g.isfinite().all() for g in gradients):
            raise ValueError("nonfinite adapter gradient")
        if diagnostic_forecast is not None and not any(g.count_nonzero() for g in gradients):
            raise RuntimeError("Both trajectory and RGB control gradients are zero before optimizer.step")
    claim_training_batch(ledger, records, assignments, regime=regime, revision=collection_id)
    optimizer.zero_grad(set_to_none=True)
    if not visible_frames:
        return UpdateResult(len(records), 0, value, False, revision, identity)

    original_weights = deepcopy(adapter.state_dict())
    original_optimizer = deepcopy(optimizer.state_dict())
    try:
        for parameter, gradient in zip(params, gradients, strict=True):
            parameter.grad = gradient
        optimizer.step()
        if any(not p.isfinite().all() for p in params):
            raise ValueError("optimizer produced nonfinite adapter parameters")
        next_identity = save_adapter(checkpoint, adapter, regime=regime, revision=revision + 1,
                                     backbone_id=backbone_id, exclusive=True)
    except BaseException:
        adapter.load_state_dict(original_weights)
        optimizer.load_state_dict(original_optimizer)
        optimizer.zero_grad(set_to_none=True)
        raise
    return UpdateResult(len(records), visible_frames, value, True, revision + 1, next_identity, objective)
