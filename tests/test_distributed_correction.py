"""CPU contracts for frozen FFN routing, checkpoint recomputation and scoped loading."""

from copy import deepcopy
from types import ModuleType, SimpleNamespace
import sys

import pytest
import torch
from torch import nn

from nndl_research.correction import distributed
from nndl_research.correction.adapter import ResidualCorrector


class Core(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([Block(), Block(), Block()])

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ffn = nn.Sequential(nn.Linear(4, 8), nn.GELU(), nn.Linear(8, 4))

    def forward(self, x):
        return x + self.ffn(x)


class Tower(nn.Module):
    def __init__(self):
        super().__init__()
        self.core = Core()


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.encoder = Tower()
        self.backbone.decoder = Tower()

    def forward(self, x):
        return self.backbone.decoder.core(self.backbone.encoder.core(x))


def test_weight_distribution_accounts_for_primary_residents():
    sizes = {f"block{i}": 3 for i in range(17)}
    owners = distributed._assign(sizes, 4, primary_resident=9)
    totals = [9 + 3*list(owners.values()).count(0)] + [3*list(owners.values()).count(i) for i in (1, 2, 3)]
    assert max(totals) - min(totals) <= 3
    assert all(owners == distributed._assign(sizes, 4, primary_resident=9) for _ in range(2))


@pytest.mark.parametrize("count", [2, 4])
def test_logical_cpu_routing_preserves_output_gradient_and_parameter_names(count):
    torch.manual_seed(19)
    reference = Policy().eval().requires_grad_(False)
    policy = deepcopy(reference)
    adapter = ResidualCorrector(4, 3)
    sibling = deepcopy(adapter)
    before = {name: p.clone() for name, p in policy.state_dict().items()}
    devices = [torch.device(f"cpu:{i}") for i in range(count)]
    distributed._place(policy, devices, primary_reserve=0)
    assert set(policy.nndl_placement["ffn_owners"].values()) == set(range(count))
    assert set(policy.state_dict()) == set(before)
    assert all(torch.equal(v, before[k]) for k, v in policy.state_dict().items())
    assert all(not p.requires_grad for p in policy.parameters())
    x = torch.randn(1, 3, 4)
    mask = torch.tensor([[False, True, True]])
    first = reference(adapter(x, mask))
    second = policy(sibling(x, mask))
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    first.square().sum().backward()
    second.square().sum().backward()
    for a, b in zip(adapter.parameters(), sibling.parameters(), strict=True):
        torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)
    assert sibling.up.weight.grad.norm() > 0
    assert all(p.grad is None for p in policy.parameters())
    with torch.inference_mode():
        torch.testing.assert_close(reference(x), policy(x), rtol=0, atol=0)


def test_scoped_loader_places_cpu_first_and_restores_on_exit(monkeypatch):
    calls = []
    class LoadedPolicy(Policy):
        @classmethod
        def from_pretrained(cls, path, device, **kwargs):
            calls.append((path, device, kwargs))
            return cls()
    loaded = ModuleType("praxis.model")
    loaded.PraxisPolicy = LoadedPolicy
    monkeypatch.setitem(sys.modules, "praxis.model", loaded)
    monkeypatch.setattr(distributed, "_cuda_devices", lambda devices: [torch.device("cpu:0"), torch.device("cpu:1")])
    original = LoadedPolicy.from_pretrained
    with pytest.raises(RuntimeError, match="scope"):
        with distributed.sharded_policy_loading(["cuda:0", "cuda:1"]):
            policy = LoadedPolicy.from_pretrained("fixture", device="cuda", routed_precision="bf16")
            assert policy.nndl_placement["world_size"] == 2
            with pytest.raises(ValueError, match="BF16"):
                LoadedPolicy.from_pretrained("fixture", device="cuda", routed_precision="nvfp4")
            raise RuntimeError("scope cleanup")
    assert LoadedPolicy.from_pretrained == original
    assert calls == [("fixture", "cpu", {"routed_precision": "bf16"})]


def test_rejects_invalid_device_allocation_and_trainable_policy():
    with pytest.raises(ValueError, match="distinct"):
        distributed._cuda_devices(["cuda:0", "cuda:0"])
    with pytest.raises(ValueError, match="indices"):
        distributed._cuda_devices(["cpu", "cuda:1"])
    with pytest.raises(ValueError, match="freeze"):
        distributed._place(Policy(), [torch.device("cpu:0"), torch.device("cpu:1")])


def test_single_device_uses_direct_loading_and_frozen_checkpointed_graph():
    calls = []
    def loader(path, device, **kwargs):
        calls.append((path, device))
        return Policy().to(device)
    device = torch.device("cpu")
    policy = distributed._load(loader, "fixture", [device])
    assert calls == [("fixture", device)]
    assert policy.nndl_placement["world_size"] == 1
    assert policy.nndl_placement["activation_checkpointing"]
    assert all(owner == 0 for owner in policy.nndl_placement["ffn_owners"].values())
    x = torch.randn(1, 3, 4, requires_grad=True)
    policy(x).square().mean().backward()
    assert x.grad.isfinite().all() and x.grad.norm() > 0
    assert all(p.grad is None for p in policy.parameters())
