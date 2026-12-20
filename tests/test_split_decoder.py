"""CPU parity test for the split pilot's streaming decoder and backward pass."""
import importlib.util
from pathlib import Path
import sys
from types import ModuleType

import torch
from torch import nn

from nndl_research.correction.native import decode_native_rgb


def test_checkpointed_wan_residuals_keep_temporal_gradients_and_restore_scope(monkeypatch):
    vendor = Path(__file__).resolve().parents[1] / "vendor/praxis-1-oss"
    monkeypatch.syspath_prepend(str(vendor))
    # The reference decoder is plain PyTorch. The separate fused encoder
    # imports Triton, which is unavailable on the CPU development host.
    name = "praxis.kernels.vae_encoder_triton"
    monkeypatch.setitem(sys.modules, name, ModuleType(name))
    spec = importlib.util.spec_from_file_location("praxis.vae", vendor / "praxis/vae.py")
    wan = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "praxis.vae", wan)
    spec.loader.exec_module(wan)

    class TinyVAE(nn.Module):
        _decoder_controller = None

        def __init__(self):
            super().__init__()
            self.decoder = nn.ModuleList([wan.ResidualBlock(2, 3), wan.ResidualBlock(3, 3)])

        @torch.no_grad()
        def decode_unit(self, latent):
            caches = wan.Caches(4)
            output = []
            for value in latent.split([1, 2, 2], dim=2):
                caches.index = 0
                for block in self.decoder:
                    value = block(value, caches)
                assert caches.index == 4
                output.append(value)
            return torch.cat(output, dim=2).tanh()

    torch.manual_seed(8)
    vae = TinyVAE().requires_grad_(False).eval()
    latent = torch.randn(1, 2, 5, 4, 5, requires_grad=True)
    originals = [block.forward for block in vae.decoder]

    def evaluate():
        rgb = decode_native_rgb(vae, latent, [], action_rows=5, commands=5)
        assert [block.forward for block in vae.decoder] == originals
        grad, = torch.autograd.grad(rgb[-1].sum(), latent)
        assert grad[:, :, 0].abs().sum() > 0
        return rgb.detach(), grad

    reference = evaluate()
    vae.nndl_checkpoint_decoder = True
    actual = evaluate()
    for expected, observed in zip(reference, actual, strict=True):
        torch.testing.assert_close(observed, expected, rtol=0, atol=0)
    assert all(parameter.grad is None for parameter in vae.parameters())
