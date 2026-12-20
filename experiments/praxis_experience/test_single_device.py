"""CPU checks for shard lifetime, single-bank staging and frozen archive qualification."""
from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS

import numpy as np
import pytest
import torch
from torch import nn

import single_device as single


CPU = torch.device("cpu")


def test_preflight_fails_before_loading(monkeypatch):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    with pytest.raises(RuntimeError, match="one CUDA"):
        single.verify()
    gib = single.GIB
    single._guard(dict(limit=24 * gib, available=22 * gib), 46 * gib)
    for cap, available, gpu in [(22, 22, 45), (26, 18, 45), (26, 26, 40)]:
        with pytest.raises(RuntimeError):
            single._guard(dict(limit=cap * gib, available=available * gib), gpu * gib)


def test_host_checks_parent_job_cgroup_and_file_cache(tmp_path, monkeypatch):
    proc = tmp_path / "proc"
    proc.mkdir()
    (proc / "meminfo").write_text(f"MemAvailable: {80 * 1024**2} kB\n")
    (proc / "self").mkdir()
    (proc / "self/cgroup").write_text("0::/job/step/python\n")
    job = tmp_path / "sys/fs/cgroup/job"
    job.mkdir(parents=True)
    for name, value in (("max", 25), ("current", 10), ("peak", 15)):
        (job / f"memory.{name}").write_text(str(value * single.GIB))
    (job / "memory.stat").write_text(f"file {8 * single.GIB}\nshmem {single.GIB}\n")
    monkeypatch.setenv("SLURM_MEM_PER_NODE", str(26 * 1024))
    monkeypatch.delenv("SLURM_MEM_PER_CPU", raising=False)
    monkeypatch.setattr(single, "Path", lambda p: tmp_path / str(p).lstrip("/"))
    result = single._host()
    assert result["limit"] == 25 * single.GIB and result["available"] == 22 * single.GIB
    assert result["groups"][0]["peak"] == 15 * single.GIB


def test_shard_copy_detaches_storage_and_preserves_routing_bias():
    raw = dict(weight=torch.ones(3, dtype=torch.bfloat16), bias=torch.tensor([.027321]))
    copies = single._place(raw, {"weight"}, CPU, False)
    for key in raw:
        assert copies[key].data_ptr() != raw[key].data_ptr()
        torch.testing.assert_close(raw[key], copies[key], atol=0, rtol=0)
        raw[key].zero_()
        assert copies[key].sum() > 0
    with pytest.raises(RuntimeError, match="Invalid BF16"):
        single._place(raw, {"bias"}, CPU, False)


def test_shards_keep_only_one_mapping_and_preserve_strict_loader(tmp_path, monkeypatch):
    paths = [tmp_path / str(i) for i in range(17)]
    for path in paths:
        path.write_bytes(b"tiny")
    keys = sorted(single.HOST_KEYS) + [f"other{i}" for i in range(557)]
    index = {key: paths[i % 17].name for i, key in enumerate(keys)}
    active = set()
    originals = {}

    @contextmanager
    def local(path, expected):
        assert not active and expected == "ok"
        active.add(path)
        try:
            yield path
        finally:
            active.remove(path)

    def read(path, names, wanted, device, cut):
        assert device == "cpu" and cut == 0 and active == {path}
        raw = {k: torch.ones(1, dtype=torch.bfloat16) for k in names}
        originals.update(raw)
        return raw

    ck = NS(weight_map=lambda path: index, _read_shard=read, load_config=lambda path: {},
            expected_dtype=lambda c, key: torch.bfloat16, __file__=__file__)
    praxis = ModuleType("praxis")
    praxis.checkpoint = ck
    monkeypatch.setitem(sys.modules, "praxis", praxis)
    monkeypatch.setattr(single.sequential, "local_file", local)
    monkeypatch.setattr(single.sequential, "manifest", lambda path: dict.fromkeys(paths, "ok"))
    monkeypatch.setattr(single, "POLICY_BYTES", len(index) * 2)
    monkeypatch.setattr(single, "BANK_BYTES", 4)
    monkeypatch.setattr(single, "GPU", CPU)
    report = {}
    with single._shards(tmp_path, report, False):
        for path in paths:
            names = [k for k, p in index.items() if p == path.name]
            copies = ck._read_shard(path, names, names, device="cpu", cut=0)
            assert not active and all(copies[k].data_ptr() != originals[k].data_ptr() for k in names)
    assert ck._read_shard is read and report["tensors"] == 567 and report["host_bytes"] == 20
    with pytest.raises(RuntimeError, match="Incomplete"):
        with single._shards(tmp_path, {}, False):
            pass
    assert ck._read_shard is read


class Layer(nn.Module):
    def __init__(self, index):
        super().__init__()
        self.routed = nn.Module()
        for i, field in enumerate(single.FIELDS):
            tensor = torch.tensor([index + i], dtype=torch.bfloat16)
            setattr(self.routed, field, nn.Parameter(tensor, requires_grad=False))

    def forward(self, x, *, router_rows):
        if router_rows is None:
            raise ArithmeticError("Injected interruption")
        return self.routed.gate_up_weight * x + self.routed.down_weight + sum(router_rows)


def test_slot_keeps_one_destination_and_restores_the_originals():
    a, b = Layer(1), Layer(3)
    host = [a.routed.gate_up_weight, b.routed.down_weight]
    slot = single.Slot(a, CPU)
    slot.attach("a", a)
    slot.attach("b", b)
    x = torch.ones(1)
    with pytest.raises(RuntimeError, match="sequential inference"):
        a(x, router_rows=(1,))
    with torch.inference_mode():
        for module, answer in [(a, 4), (b, 8), (a, 4)]:
            assert module(x, router_rows=(1,)).item() == answer
            assert a.routed.gate_up_weight is host[0] and b.routed.down_weight is host[1]
        with pytest.raises(ArithmeticError):
            b(x, router_rows=None)
        assert b.routed.down_weight is host[1] and not slot.busy
        assert a(x, router_rows=(1,)).item() == 4
    assert slot.traffic()["layers"] == {"a": 3, "b": 1} and slot.traffic()["bytes"] == 16


class Policy(nn.Module):
    dtype = torch.bfloat16

    def __init__(self):
        super().__init__()
        self.backbone = nn.Module()
        core = nn.Module()
        self.backbone.decoder = nn.Module()
        self.backbone.decoder.core = core
        core.blocks = nn.ModuleList([nn.Identity()])
        for i in range(1, 6):
            block = nn.Module()
            block.ffn = Layer(i)
            core.blocks.append(block)
        self.eval()


class Pipe:
    device = CPU

    def __init__(self):
        self._text_cache = {}
        self.text = NS(model=nn.Linear(1, 2), encode=lambda prompts: [torch.ones(1, dtype=torch.bfloat16)])
        self.policy = Policy()

    def encode_text(self, prompt):
        if prompt not in self._text_cache:
            self._text_cache[prompt] = self.text.encode([prompt])[0]
        return self._text_cache[prompt]

    def encode_uncond_text(self):
        return self.encode_text(" ")

    def session(self, **kwargs):
        def step(obs):
            self.encode_text(kwargs["prompt"])
            for _ in range(2):
                for name in single.LAYERS:
                    self.policy.get_submodule(name)(torch.ones(1), router_rows=(1,))
            return NS(seed=kwargs["seed"], commands=(np.zeros((21, 12)), np.zeros(21)))
        return NS(step=step)


@pytest.fixture
def tiny(monkeypatch):
    praxis = ModuleType("praxis")

    def tile(a, b, h, w, device):
        return torch.from_numpy(np.concatenate((a, b), axis=2)).permute(3, 0, 1, 2)[None]

    praxis.single_arm = NS(tile_clip=tile, wire_to_arrays=lambda x: x, _tile_view=None, TILE_U8_PINNED=True)
    monkeypatch.setitem(sys.modules, "praxis", praxis)
    monkeypatch.setitem(sys.modules, "praxis.robot_io", NS(text_encoder_prompt=lambda prompt: prompt))
    monkeypatch.setattr(single, "GPU", CPU)
    monkeypatch.setattr(single, "POLICY_BYTES", 20)
    monkeypatch.setattr(single, "BANK_BYTES", 4)
    monkeypatch.setattr(single, "_host", lambda: {})
    monkeypatch.setattr(single, "verify", lambda: {"ok": True})
    monkeypatch.setattr(single, "_shards", lambda *args: nullcontext())
    monkeypatch.setattr(single.device, "load", lambda root: (Pipe(), {}))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d: (4 * single.GIB, 46 * single.GIB))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "fixture")
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda d=None: 1)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda d=None: 2)
    monkeypatch.setenv("SLURM_JOB_ID", "example")


def test_scoped_load_rejects_missing_prompts_and_duplicate_pipelines(tiny, tmp_path):
    originals = single.device.verify, single.device.load
    with single.single_loading(["push", "lift", "push"], pin=False) as state:
        pipe, _ = single.device.load(tmp_path)
        assert state.report["text"]["embeddings"] == 3 and pipe.text.model is None
        assert pipe.encode_text("lift").item() == 1
        with pytest.raises(RuntimeError, match="prompt"):
            pipe.encode_text("other")
        with pytest.raises(RuntimeError, match="one pipeline"):
            single.device.load(tmp_path)
    assert originals == (single.device.verify, single.device.load)


def test_failed_load_restores_api_and_rejects_low_free_memory(tiny, tmp_path, monkeypatch):
    originals = single.device.verify, single.device.load
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d: (1, 2))
    with pytest.raises(RuntimeError, match="3 GiB"):
        with single.single_loading(["push"], pin=False):
            single.device.load(tmp_path)
    assert originals == (single.device.verify, single.device.load)


def test_qualification_measures_ten_bank_copies_per_call_and_cross_device_difference(tiny, tmp_path):
    runs = tmp_path / "runs"
    for seed, task in enumerate(single.ORIGINS):
        folder = runs / "option-b-capture-v2" / f"{task}-2000"
        folder.mkdir(parents=True)
        (folder / "summary.json").write_text(json.dumps(dict(prompt=task, job_id="test")))
        np.savez(folder / "call_000.npz", observed_canvas=np.zeros((1, 224, 832, 3), np.uint8),
                 observed_pose=np.zeros((1, 7)), observed_grip=np.zeros(1), proposed_pose=np.ones((21, 12)),
                 proposed_grip=np.ones(21), seed=seed)
    result = single.qualify(tmp_path, archive_only=True, pin=False)
    out = runs / "praxis-device-example"
    assert result == json.loads((out / "single.json").read_text())
    assert result["traffic"]["calls"] == 30 and result["traffic"]["bytes"] == 120
    assert result["completed"] and result["rtx"]["status"] == "missing"
    assert all(not v["exact_pose"] for v in result["archive"]["results"])
    ref = runs / single.REFERENCE
    ref.mkdir()
    baseline = result["archive"]
    for i, row in enumerate(baseline["results"]):
        row["platform"] = "NVIDIA RTX PRO 6000"
        pose = np.zeros((21, 12))
        pose[:, 0] = .001
        np.savez(ref / f"call-{i}.npz", pose=pose, grip=np.zeros(21), reference=np.ones_like(pose),
                 reference_grip=np.ones(21))
    (ref / "complete.json").write_text(json.dumps(baseline))
    comparison = single._comparison(out, ref, single.pair._archive(out))
    assert comparison["exact"] is False and comparison["results"][0]["exact_grip"]
    assert comparison["results"][0]["position_mm"] == pytest.approx(1.)
