"""Frozen CoTracker3 readout with gradients to imagined RGB frames."""

from hashlib import file_digest, sha256
import importlib
import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

COTRACKER_COMMIT = "82e02e8029753ad4ef13cf06be7f4fc5facdda4d"


class FrozenPointTracker(nn.Module):
    """Adapt the raw offline model to one observed query and T imagined frames.

    CoTracker detaches its intermediate coordinate estimates. Its final update
    still differentiates image correlations. Treat this as the upstream surrogate
    derivative and qualify its usefulness on source examples before training.
    """

    def __init__(self, model, *, identity, iterations=6, support_grid=6, support_points=None):
        super().__init__()
        if not identity or iterations < 1 or support_grid < 0:
            raise ValueError("Supply tracker identity, positive iterations and nonnegative support grid")
        self.model = model.eval().requires_grad_(False)
        self.identity = identity
        self.iterations, self.support_grid = iterations, support_grid
        if support_grid and support_points is None:
            from cotracker.models.core.model_utils import get_points_on_a_grid
            support_points = get_points_on_a_grid
        self.support_points = support_points
        self.train(False)

    def train(self, mode=True):
        super().train(False)
        self.model.eval()
        return self

    def forward(self, pre_action_rgb, forecast_rgb, query_xy_px):
        if pre_action_rgb.ndim != 3 or forecast_rgb.ndim != 4:
            raise ValueError("Use [3,H,W] observed RGB and [T,3,H,W] forecast RGB")
        if forecast_rgb.shape[1:] != pre_action_rgb.shape or pre_action_rgb.shape[0] != 3:
            raise ValueError("Observed and forecast exterior tiles must share dimensions")
        if min(pre_action_rgb.shape[-2:]) < 2 or forecast_rgb.shape[0] < 1:
            raise ValueError("Use a nonempty forecast and image dimensions of at least two pixels")
        for frame in (pre_action_rgb, forecast_rgb):
            if not frame.is_floating_point() or not torch.isfinite(frame).all():
                raise ValueError("Supply finite floating RGB in [0,1]")
            if (frame.detach() < 0).any() or (frame.detach() > 1).any():
                raise ValueError("Supply floating RGB in [0,1]")
        device = forecast_rgb.device
        if pre_action_rgb.device != device:
            raise ValueError("Place observed and imagined RGB on the same device")
        if any(p.device != device for p in self.model.parameters()):
            raise ValueError("Place the frozen tracker on the forecast device")
        query = torch.as_tensor(query_xy_px, device=device, dtype=torch.float32).detach()
        h, w = pre_action_rgb.shape[-2:]
        if query.shape != (2,) or not torch.isfinite(query).all():
            raise ValueError("Supply one finite observed (x,y) query")
        if (query < 0).any() or (query > query.new_tensor([w - 1, h - 1])).any():
            raise ValueError("The query must lie inside the observed tile")
        mh, mw = self.model.model_resolution
        scale = query.new_tensor([(mw - 1) / (w - 1), (mh - 1) / (h - 1)])
        with torch.enable_grad():
            # Frame zero supplies query appearance; every returned row remains imagined.
            frames = torch.cat((pre_action_rgb.detach()[None], forecast_rgb), dim=0).float()
            video = F.interpolate(frames, (mh, mw), mode="bilinear", align_corners=True)[None] * 255.0
            queries = torch.cat((query.new_zeros(1), query * scale))[None, None]
            if self.support_grid:
                grid = self.support_points(self.support_grid, (mh, mw), device=device)
                support = torch.cat((torch.zeros_like(grid[..., :1]), grid), dim=-1)
                queries = torch.cat((queries, support), dim=1)
            tracks, visibility, confidence, _ = self.model(video, queries, iters=self.iterations, is_train=False)
            expected = (1, len(frames), queries.shape[1], 2)
            if tracks.shape != expected or not torch.isfinite(tracks).all():
                raise ValueError("Tracker returned invalid coordinate shape or values")
            positions = tracks[0, 1:, 0] / scale
            # Visibility/confidence are diagnostics; executed visibility defines the loss mask.
            return positions


def _verify_imported_modules(source, hashes):
    for relative, digest in hashes.items():
        path = Path(relative)
        if path.suffix != ".py":
            continue
        parts = path.with_suffix("").parts
        name = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        if name not in sys.modules:
            continue
        loaded = getattr(sys.modules[name], "__file__", None)
        if not loaded or Path(loaded).resolve() != source / path:
            raise ValueError(f"Another CoTracker source tree supplies {name}: {loaded}")
        if sha256(Path(loaded).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Imported CoTracker source hash mismatch: {name}")


def _import_verified_cotracker(source, hashes):
    # Cached package children take precedence over Python's import search path.
    _verify_imported_modules(source, hashes)
    sys.path.insert(0, str(source))
    try:
        core = importlib.import_module("cotracker.models.core.cotracker.cotracker3_offline")
        grid = importlib.import_module("cotracker.models.core.model_utils")
        _verify_imported_modules(source, hashes)
        return core, grid.get_points_on_a_grid
    finally:
        sys.path.remove(str(source))


def load_frozen_cotracker(source, checkpoint, *, device="cpu", iterations=6, support_grid=6):
    """Load the audited raw offline model and verified local weights without network calls."""
    source, checkpoint = Path(source).resolve(), Path(checkpoint).resolve()
    specification = Path(__file__).with_name("tracker_spec.json")
    expected = json.loads(specification.read_text())
    if expected["source_commit"] != COTRACKER_COMMIT:
        raise ValueError("Tracker source specification differs from implementation")
    for name, digest in expected["source_sha256"].items():
        if sha256((source / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"CoTracker source hash mismatch: {name}")
    with torch.random.fork_rng(devices=[]), checkpoint.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != expected["checkpoint_sha256"]:
            raise ValueError("CoTracker checkpoint hash mismatch")
        module, support_points = _import_verified_cotracker(source, expected["source_sha256"])
        model = module.CoTrackerThreeOffline(stride=4, corr_radius=3, window_len=60)
        stream.seek(0)
        weights = torch.load(stream, map_location="cpu", weights_only=True)
        model.load_state_dict(weights.get("model", weights), strict=True)
    identity = "cotracker3:" + sha256(json.dumps(dict(
        source=COTRACKER_COMMIT, weights=expected["checkpoint_sha256"],
        iterations=iterations, support_grid=support_grid, wrapper="prequery-float-v1",
    ), sort_keys=True).encode()).hexdigest()
    return FrozenPointTracker(model.to(device), identity=identity,
                              iterations=iterations, support_grid=support_grid, support_points=support_points)
