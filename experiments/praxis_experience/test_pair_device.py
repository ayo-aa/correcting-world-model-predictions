"""CPU tests for scoped loading, host transfers and the excluded qualification branch."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace as NS

import numpy as np
import pytest
import torch
from torch import nn

import pair_device as pair


def test_hardware_verification_rejects_a_single_card(monkeypatch):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    with pytest.raises(RuntimeError, match="two CUDA"):
        pair.verify()


def test_host_route_preserves_keyword_arguments_gradients_and_traffic():
    class Layer(nn.Module):
        def forward(self, x, *, router_rows):
            return x * sum(router_rows)

    layer = Layer()
    cpu = torch.device("cpu")
    pair._route_ffn(layer, cpu)
    x = torch.ones(4, requires_grad=True)
    layer(x, router_rows=(1, 2, 3)).sum().backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, 6.))
    assert layer.forward.host_route == dict(target="cpu", calls=1, bytes=32)
    with torch.inference_mode():
        for dtype in (torch.float32, torch.bfloat16):
            pair._transfer_check(cpu, cpu, dtype)
    layer.forward = lambda x: (x, x)
    pair._route_ffn(layer, cpu)
    with pytest.raises(RuntimeError, match="one tensor"):
        layer(x)


class Policy(nn.Module):
    dtype = torch.bfloat16

    def __init__(self):
        super().__init__()
        self.backbone = nn.Module()
        self.register_buffer("primary", torch.ones(1))
        for name in ("encoder", "decoder"):
            tower = nn.Module()
            setattr(self.backbone, name, tower)
            tower.core = nn.Module()
            block = nn.Module()
            block.ffn = nn.Linear(2, 2, bias=False, dtype=self.dtype)
            tower.core.blocks = nn.ModuleList([block])

    @classmethod
    def from_pretrained(cls, path, device, **kwargs):
        assert device == "cpu" and path == "example"
        return cls()


@pytest.fixture
def dual(monkeypatch):
    # The meta device gives tensors an independent owner on CPU-only hosts.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from nndl_research.correction import distributed
    module = ModuleType("praxis.model")
    module.PraxisPolicy = Policy
    monkeypatch.setitem(sys.modules, "praxis.model", module)
    devices = (torch.device("cpu"), torch.device("meta"))
    placement = pair._placement
    monkeypatch.setattr(pair, "_placement", lambda policy: placement(policy, devices))
    monkeypatch.setattr(pair, "DEVICES", devices)
    monkeypatch.setattr(distributed, "_cuda_devices", lambda args: devices)
    checks, reserve = [], []
    assign = distributed._assign

    def assigned(sizes, count, resident):
        reserve.append(resident)
        return assign(sizes, count, resident)

    def load(root):
        policy = Policy.from_pretrained("example", device="cuda", routed_precision="bf16")
        return NS(policy=policy, device=devices[0]), {"root": root}

    monkeypatch.setattr(distributed, "_assign", assigned)
    monkeypatch.setattr(pair, "verify", lambda: checks.append(True))
    monkeypatch.setattr(pair.device, "load", load)
    return distributed, checks, reserve


def test_real_loader_uses_cpu_first_and_restores_scoped_functions(dual):
    distributed, checks, reserve = dual
    original = pair.device.verify, pair.device.load, distributed._route_ffn, Policy.from_pretrained
    with pair.paired_loading() as state:
        pair.device.verify()
        pipe, cfg = pair.device.load("root")
        assert state.pipe is pipe and state.cfg is cfg
        assert state.report["policy"]["verified_bytes"] == [4, 16]
        assert reserve == [18 * 1024**3 + 4] and checks == [True]
        assert distributed._route_ffn == original[2] and Policy.from_pretrained == original[3]
        pipe.policy.nndl_placement["ffn_owners"]["decoder.0"] = 0
        with pytest.raises(RuntimeError, match="Incorrect owner"):
            pair._placement(pipe.policy)
    assert (pair.device.verify, pair.device.load, distributed._route_ffn, Policy.from_pretrained) == original


def test_loader_restores_every_patch_after_failure(dual, monkeypatch):
    distributed, _, _ = dual

    def fail(root):
        assert distributed._route_ffn is pair._route_ffn
        raise RuntimeError("Interrupted load.")

    monkeypatch.setattr(pair.device, "load", fail)
    original = pair.device.verify, pair.device.load, distributed._route_ffn, Policy.from_pretrained
    with pytest.raises(RuntimeError, match="Interrupted"):
        with pair.paired_loading():
            pair.device.load("root")
    assert (pair.device.verify, pair.device.load, distributed._route_ffn, Policy.from_pretrained) == original


def test_archive_qualification_uses_same_inputs_and_records_both_devices(dual, monkeypatch):
    # Exercise the real archive loop with synthetic images and a CPU policy double.
    praxis = ModuleType("praxis")
    calls = []
    pose, grip = np.zeros((21, 12)), np.zeros(21)

    def tile(a, b, h, w, device):
        assert device == "cuda:0" and (h, w) == (224, 416)
        return torch.from_numpy(np.concatenate((a, b), axis=2)).permute(3, 0, 1, 2)[None]

    praxis.single_arm = NS(tile_clip=tile, wire_to_arrays=lambda x: x, _tile_view=None, TILE_U8_PINNED=True)
    monkeypatch.setitem(sys.modules, "praxis", praxis)
    original = pair.device.load

    def load(root):
        pipe, cfg = original(root)

        def session(**kwargs):
            def step(obs):
                calls.append(kwargs["seed"])
                pipe.policy.backbone.encoder.core.blocks[0].ffn.forward.host_route["calls"] += 1
                return NS(seed=kwargs["seed"], commands=(pose, grip))
            return NS(step=step)

        pipe.session = session
        return pipe, cfg

    monkeypatch.setattr(pair.device, "load", load)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "fixture")
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda d=None: 1)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda d=None: 2)
    monkeypatch.setenv("SLURM_JOB_ID", "example")
    with TemporaryDirectory() as folder:
        runs = Path(folder) / "runs"
        for seed, task in enumerate(("peg_in_hole_6mm", "stack_three_blocks")):
            root = runs / "option-b-capture-v2" / f"{task}-2000"
            root.mkdir(parents=True)
            (root / "summary.json").write_text(json.dumps(dict(prompt=task, job_id="test")))
            np.savez(root / "call_000.npz", observed_canvas=np.zeros((1, 224, 832, 3), np.uint8),
                     observed_pose=np.zeros((1, 7)), observed_grip=np.zeros(1), proposed_pose=pose,
                     proposed_grip=grip, seed=seed)
        pair.qualify(Path(folder), archive_only=True)
        result = json.loads((runs / "praxis-device-example" / "pair.json").read_text())
    assert calls == [0, 1, 0] and result["archive"]["repeat"] and result["completed"]
    assert result["traffic"]["calls"] == 3 and result["peak_reserved"] == [2, 2]
    assert all(q["exact_pose"] and q["exact_grip"] for q in result["archive"]["results"])
    assert praxis.single_arm.TILE_U8_PINNED is True and "live" not in result


def test_replan_changes_grip_and_requires_a_new_call(monkeypatch):
    import critic_rollouts
    env = NS(task=NS(_pad_ids={1: "left", 2: "right"}), model=NS(geom_friction=np.ones((3, 3))))
    parent = dict(scene=pair.SCENE, initial="start", prompt="Lift the cube.", seed=123)
    source = dict(steps=np.array([[0, 21, 0, 123], [21, 24, 1, 124], [45, 24, 1, 125]]),
                  inputs=np.array(["a", "b", "c"]), original=np.zeros((69, 13)), latent=np.zeros((3, 2)),
                  images=np.zeros((3, 2)), qpos=np.zeros((70, 3)), qvel=np.zeros((70, 3)))
    timing = np.array([[0., 0., 1.], [0., 0., 1.], [1., 0., 0.]])

    def episode(sim, scene, label, index, trial, memory, pipe, memo, protocol):
        assert scene == pair.SCENE and len(memo) == 2 and trial.action == 1
        x = source["original"]
        issued = x.copy()
        issued[21:33] = trial.select(label, memory, None, x[21:33], x[:21], x[:21], None, None, None)[0]
        meta = dict(**parent, first_change=22, summary=dict(success_tick=None), retained=None,
                    contact_checks=0, deadline=len(x))
        return meta, dict(**source, issued=issued, physical=issued, timing=timing)

    monkeypatch.setattr(critic_rollouts, "episode", episode)
    result = pair._replan(env, None, parent, source)
    assert result["changed_at"] == 22 and result["live_calls"] == 1
    timing[2, 2] = 1.
    with pytest.raises(RuntimeError, match="new policy call"):
        pair._replan(env, None, parent, source)
