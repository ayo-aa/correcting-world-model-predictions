"""Simulate switching GPU context between the forward and backward calls."""
from contextlib import contextmanager
import torch
from nndl_research.correction.distributed import _checkpoint_block


def test_recompute_reselects_primary_and_restores_callers_device(monkeypatch):
    state = [0]
    calls = []
    monkeypatch.delenv("NNDL_TRACE_RECOMPUTE", raising=False)

    @contextmanager
    def device(d):
        previous = state[0]
        state[0] = d.index
        try:
            yield
        finally:
            state[0] = previous

    class Layer(torch.nn.Module):
        def forward(self, x, *, scale):
            calls.append(state[0])
            return x.sin() * scale

    monkeypatch.setattr(torch.cuda, "device", device)
    block = Layer()
    _checkpoint_block(block, torch.device("cuda:0"))
    x = torch.linspace(-1, 1, 10, requires_grad=True)
    score = block(x, scale=3).sum()
    state[0] = 1
    grad, = torch.autograd.grad(score, x)
    assert calls == [0, 0] and state == [1]
    torch.testing.assert_close(grad, 3*x.cos())
    with torch.no_grad():
        block(x, scale=2)
    assert calls[-1] == 0 and state == [1]
