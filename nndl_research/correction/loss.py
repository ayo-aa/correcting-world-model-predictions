"""Scene- and source-balanced supervision at aligned native frame times."""

from dataclasses import dataclass
from typing import Sequence

from nndl_research.data.cohorts import SOURCES

import torch
from torch import Tensor
from torch.nn.functional import smooth_l1_loss


@dataclass(frozen=True)
class SceneTrajectory:
    task: str
    predicted_xy_px: Tensor
    target_xy_px: Tensor
    executed_visible: Tensor
    image_hw: tuple[int, int]

    @classmethod
    def from_record(cls, record, predicted_xy_px: Tensor):
        """Align the differentiable native tracker output to a validated execution record."""
        from nndl_research.data import validate_record
        validate_record(record, require_replay=True)
        m, a = record.metadata, record.arrays
        if predicted_xy_px.shape != (len(a["forecast_tick"]), 2):
            raise ValueError("tracker must supply two pixel coordinates for every forecast row")
        indices = torch.as_tensor(a["executed_row"], dtype=torch.long, device=predicted_xy_px.device)
        target = torch.as_tensor(a["target_xy_px"], device=predicted_xy_px.device)
        mask = torch.as_tensor(a["executed_visible"], device=predicted_xy_px.device)
        return cls(m["task"], predicted_xy_px[indices], target, mask, tuple(m["image_hw"]))


@dataclass(frozen=True)
class BatchLoss:
    value: Tensor
    executions: int
    visible_frames: int


def source_balanced_loss(scenes: Sequence[SceneTrajectory], regime: str) -> BatchLoss:
    if regime not in SOURCES:
        raise ValueError("unknown source regime")
    sources = sorted(SOURCES[regime])
    losses = {task: [] for task in sources}
    visible_frames = 0
    for scene in scenes:
        if scene.task not in losses:
            raise ValueError(f"task {scene.task} is outside source regime {regime}")
        pred, target, mask = scene.predicted_xy_px, scene.target_xy_px, scene.executed_visible
        if pred.ndim != 2 or pred.shape[1] != 2 or target.shape != pred.shape:
            raise ValueError("expected aligned [frames, 2] coordinates")
        if mask.shape != pred.shape[:1] or mask.dtype != torch.bool:
            raise ValueError("expected an executed-visible boolean per frame")
        if not pred.is_floating_point() or not target.is_floating_point():
            raise TypeError("coordinates must be floating point")
        if pred.device != target.device or mask.device != pred.device:
            raise ValueError("coordinates and visibility must share a device")
        height, width = scene.image_hw
        if min(height, width) < 2:
            raise ValueError("both image dimensions must exceed one")
        xy = pred[mask].float()
        labels = target.detach()[mask].float()
        if not torch.isfinite(xy).all() or not torch.isfinite(labels).all():
            raise ValueError("visible coordinates must be finite")
        visible_frames += xy.shape[0]
        scale = xy.new_tensor([width - 1, height - 1])
        loss = smooth_l1_loss(xy / scale, labels / scale) if xy.numel() else xy.sum()
        losses[scene.task].append(loss)
    if any(not group for group in losses.values()):
        raise ValueError("allocate at least one scene to each source in the regime")
    means = [torch.stack(group).mean() for group in losses.values()]
    return BatchLoss(torch.stack(means).mean(), len(scenes), visible_frames)


def step_if_visible(batch: BatchLoss, optimizer: torch.optim.Optimizer) -> bool:
    optimizer.zero_grad(set_to_none=True)
    if batch.visible_frames == 0:
        return False
    batch.value.backward()
    optimizer.step()
    return True


@dataclass(frozen=True)
class RGBBatchLoss:
    value: Tensor
    executions: int
    aligned_frames: int


def whole_frame_rgb_loss(records_and_forecasts, regime: str) -> RGBBatchLoss:
    """Compare floating exterior RGB [T,3,H,W] to executed frames on the native clock."""
    from nndl_research.data import validate_record

    if regime not in SOURCES:
        raise ValueError("unknown source regime")
    losses = {task: [] for task in sorted(SOURCES[regime])}
    aligned_frames = 0
    for record, forecast in records_and_forecasts:
        validate_record(record, require_replay=True)
        meta, arrays = record.metadata, record.arrays
        task = meta["task"]
        if task not in losses:
            raise ValueError(f"task {task} is outside source regime {regime}")
        h, w = meta["image_hw"]
        if forecast.shape != (len(arrays["forecast_tick"]), 3, h, w):
            raise ValueError("expected one complete exterior RGB tile per forecast row in [T,3,H,W]")
        if not forecast.is_floating_point():
            raise TypeError("supply differentiable floating RGB in [0,1]")
        if not ((forecast >= 0) & (forecast <= 1)).all():
            raise ValueError("forecast RGB must be finite and in [0,1]")
        phase = meta["forecast_phase"]
        rows = torch.as_tensor(arrays["executed_row"], dtype=torch.long, device=forecast.device)
        actual = torch.from_numpy(arrays[f"{phase}_rgb"]).to(device=forecast.device, dtype=torch.float32)
        target = actual.permute(0, 3, 1, 2).div(255)
        aligned = forecast.index_select(0, rows).float()
        scene = (aligned - target).square().mean() if rows.numel() else aligned.sum()
        losses[task].append(scene)
        aligned_frames += rows.numel()
    if any(not group for group in losses.values()):
        raise ValueError("allocate at least one scene to every source in the regime")
    means = [torch.stack(group).mean() for group in losses.values()]
    return RGBBatchLoss(torch.stack(means).mean(), sum(map(len, losses.values())), aligned_frames)
