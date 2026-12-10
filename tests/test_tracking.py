import pytest
import torch
from torch import nn

from nndl_research.tracking import FrozenPointTracker


class CoordinateCore(nn.Module):
    model_resolution = (8, 12)

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.5))
        self.received = None

    def forward(self, video, queries, **kwargs):
        self.received = (video.detach(), queries.detach(), kwargs)
        signal = video.mean((2, 3, 4)) * self.weight / 255
        tracks = queries[..., 1:][:, None] + signal[:, :, None, None]
        diagnostics = torch.zeros_like(tracks[..., 0])
        return tracks, diagnostics, diagnostics, None


def test_observed_query_prepend_scale_and_gradient_boundary():
    core = CoordinateCore()
    tracker = FrozenPointTracker(core, identity="test", support_grid=0)
    observed = torch.zeros(3, 5, 7, requires_grad=True)
    predicted = torch.full((3, 3, 5, 7), 0.4, requires_grad=True)
    query = torch.tensor([3., 2.], requires_grad=True)
    positions = tracker(observed, predicted, query)
    video, queries, settings = core.received
    assert video.shape == (1, 4, 3, 8, 12)
    torch.testing.assert_close(video[:, 0], torch.zeros_like(video[:, 0]))
    torch.testing.assert_close(queries[0, 0], torch.tensor([0., 5.5, 3.5]))
    scale = torch.tensor([11/6, 7/4])
    torch.testing.assert_close(positions, query.detach()[None].expand(3, 2) + 0.2/scale)
    positions.sum().backward()
    assert (predicted.grad.flatten(1).abs().sum(1) > 0).all()
    assert observed.grad is None and query.grad is None and core.weight.grad is None
    tracker.train()
    assert not core.training and not tracker.training and not core.weight.requires_grad


def test_low_confidence_coordinates_remain_in_loss():
    tracker = FrozenPointTracker(CoordinateCore(), identity="test", support_grid=0)
    predicted = torch.ones(2, 3, 4, 4, requires_grad=True)
    positions = tracker(torch.zeros(3, 4, 4), predicted, torch.tensor([3., 3.]))
    assert (positions > 3).all()  # No confidence filter or coordinate clamp.
    assert positions.requires_grad


@pytest.mark.parametrize("query", [[-1., 0.], [0., 4.], [float("nan"), 1.]])
def test_invalid_query_rejected(query):
    tracker = FrozenPointTracker(CoordinateCore(), identity="test", support_grid=0)
    with pytest.raises(ValueError):
        tracker(torch.zeros(3, 4, 4), torch.zeros(2, 3, 4, 4), query)


def test_rgb_range_rejected():
    tracker = FrozenPointTracker(CoordinateCore(), identity="test", support_grid=0)
    with pytest.raises(ValueError):
        tracker(torch.zeros(3, 4, 4), torch.full((2, 3, 4, 4), 255.), [1., 1.])


def test_cached_foreign_dependency_is_rejected_before_import(tmp_path, monkeypatch):
    from hashlib import sha256
    import sys
    from types import ModuleType
    from nndl_research.tracking import _import_verified_cotracker

    relative = "cotracker/models/core/model_utils.py"
    source_path = tmp_path / "selected" / relative
    other_path = tmp_path / "other" / relative
    for path in (source_path, other_path):
        path.parent.mkdir(parents=True)
        path.write_text("ORIGIN = 'same verified bytes'\n")
    digest = sha256(source_path.read_bytes()).hexdigest()
    cached = ModuleType("cotracker.models.core.model_utils")
    cached.__file__ = str(other_path)
    monkeypatch.setitem(sys.modules, cached.__name__, cached)
    with pytest.raises(ValueError, match="Another CoTracker source tree supplies cotracker.models.core.model_utils"):
        _import_verified_cotracker(tmp_path / "selected", {relative: digest})
    cached.__file__ = str(source_path)
    source_path.write_text("ORIGIN = 'modified'\n")
    with pytest.raises(ValueError, match="Imported CoTracker source hash mismatch"):
        _import_verified_cotracker(tmp_path / "selected", {relative: digest})
