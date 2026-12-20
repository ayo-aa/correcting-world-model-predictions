"""The mixed decoder storage path preserves values and their full derivatives."""
import pytest
import torch
from torch.utils.checkpoint import checkpoint

from nndl_research.correction.native import _SavedActivations


@pytest.mark.parametrize("limit", [0, 24, 4096])
def test_preserves_views_and_partial_spills(limit):
    store = _SavedActivations(limit)
    x = torch.arange(24, dtype=torch.float32).view(4, 6)[:, ::2]
    snapshot = x.clone()
    first, second = store.pack(x[0:2]), store.pack(x)
    assert store.kept <= limit and store.kept + store.offloaded == 72
    if limit == 24:
        assert store.kept == 24 and store.offloaded == 48
    x.add_(3)
    torch.testing.assert_close(store.unpack(first), snapshot[:2], rtol=0, atol=0)
    torch.testing.assert_close(store.unpack(second), snapshot, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_checkpoint_gradient_matches_cpu_storage(device):
    def run(context):
        x = torch.linspace(-.2, .8, 60, device=device).reshape(3, 4, 5).requires_grad_()
        with context:
            a = x.transpose(1, 2).sin()
            b = checkpoint(lambda m: m.cos() * m, a, use_reentrant=False)
            loss = (b * a).sum()
        return loss.detach(), torch.autograd.grad(loss, x)[0]

    store = _SavedActivations(480)
    expected = run(torch.autograd.graph.save_on_cpu(pin_memory=False))
    actual = run(torch.autograd.graph.saved_tensors_hooks(store.pack, store.unpack))
    assert store.kept == 480 and store.offloaded > 0
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_invalid_size():
    with pytest.raises(ValueError):
        _SavedActivations(-1)
