"""Qualify frozen Praxis on one GPU by streaming five BF16 decoder banks.

Collectors can enter single_loading(prompts) with the complete set of raw
task prompts. Each text embedding uses the native one-prompt CUDA call.
Only qualify() reads calibration archives and runs the excluded live scene.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from functools import wraps
import gc
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import cpu_praxis as cpu
import pair_device as pair
import praxis_device as device
import sequential_weights as sequential
from loop_plan import ORIGINS, SETTINGS_SHA, sha
from pair_device import require

GIB = 1024**3
GPU = torch.device("cuda:0")
POLICY_BYTES = 54_404_746_968
BANK_BYTES = 3_019_898_880
LAYERS = tuple(f"backbone.decoder.core.blocks.{i}.ffn" for i in range(1, 6))
FIELDS = ("gate_up_weight", "down_weight")
HOST_KEYS = frozenset(f"{name}.routed.{field}" for name in LAYERS for field in FIELDS)
REFERENCE = "praxis-device-14537835"


def _host():
    """Account for the scheduler limit and parent cgroups, including the job cgroup."""
    limits, available, groups = [], [], []
    for key, scale in (("SLURM_MEM_PER_NODE", 1),
                       ("SLURM_MEM_PER_CPU", int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))):
        value = int(os.environ.get(key) or 0)
        if value:
            limits.append(value * scale * 1024**2)
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            available.append(int(line.split()[1]) * 1024)
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        _, controllers, group = line.split(":", 2)
        if controllers and "memory" not in controllers.split(","):
            continue
        base = Path("/sys/fs/cgroup") if not controllers else Path("/sys/fs/cgroup/memory")
        current = base / group.lstrip("/")
        while current.is_relative_to(base):
            def number(filename):
                file = current / filename
                value = file.read_text().strip() if file.is_file() else ""
                return int(value) if value.isdecimal() else None
            cap = number("memory.max" if not controllers else "memory.limit_in_bytes")
            if cap and cap < 2**60:
                limits.append(cap)
                used = number("memory.current" if not controllers else "memory.usage_in_bytes")
                peak = number("memory.peak" if not controllers else "memory.max_usage_in_bytes")
                groups.append(dict(limit=cap, current=used, peak=peak))
                if used is not None:
                    # File cache is reclaimable. The staged memory file and pinned pages stay charged.
                    stat = dict(row.split() for row in (current / "memory.stat").read_text().splitlines())
                    file = int(stat.get("file", stat.get("total_cache", 0)))
                    reclaimable = max(0, file - int(stat.get("shmem", stat.get("total_shmem", 0))))
                    available.append(cap - max(0, used - reclaimable))
            current = current.parent
    return dict(limit=min(limits, default=None), available=min(available, default=None), groups=groups)


def _guard(host, free):
    # Five pinned pairs may round up to 15 GiB. Leave room for one shard,
    # the VAE or text loader, Python and compilation.
    require(host["limit"] is not None and host["limit"] >= 23 * GIB,
            "A scheduler or cgroup allocation of at least 23 GiB is required.")
    require(host["available"] is not None and host["available"] >= 21 * GIB,
            "At least 21 GiB of host memory must be available before loading.")
    require(free >= 44 * GIB, "At least 44 GiB of free GPU memory is required before loading.")


def verify():
    require(torch.cuda.device_count() == 1, "Expose exactly one CUDA device.")
    torch.cuda.init()
    prop = torch.cuda.get_device_properties(GPU)
    require(prop.major >= 8 and torch.cuda.is_bf16_supported(), "The GPU must run native BF16.")
    with torch.random.fork_rng(devices=[0]):
        error = pair._grouped_mm(GPU)
    host, free = _host(), torch.cuda.mem_get_info(GPU)[0]
    info = dict(name=prop.name, memory=prop.total_memory, free=free,
                capability=[prop.major, prop.minor], grouped_error=error, host=host,
                torch=str(torch.__version__), cuda=torch.version.cuda)
    cpu.log("Single GPU preflight", info)
    _guard(host, free)
    return info


def _place(source, host_keys, target, pin):
    """Detach every tensor from the short-lived shard mapping before closing it."""
    placed = {}
    for name, tensor in source.items():
        if name in host_keys:
            require(tensor.dtype == torch.bfloat16 and tensor.device.type == "cpu"
                    and tensor.is_contiguous(), f"Invalid BF16 bank tensor {name}.")
            placed[name] = torch.empty_like(tensor, device="cpu", pin_memory=pin).copy_(tensor)
        else:
            placed[name] = tensor.to(target, copy=True)
    return placed


@contextmanager
def _shards(folder, report, pin):
    from praxis import checkpoint as ck

    files = sequential.manifest(folder)
    index = ck.weight_map(folder)
    config = ck.load_config(folder)
    require(len(files) == 17 and len(index) == 567 and HOST_KEYS <= index.keys(),
            "Expected the full Praxis 1 DROID checkpoint with five decoder banks.")
    require(max(path.stat().st_size for path in files) <= 5 * GIB, "The largest shard exceeds 5 GiB.")
    original = ck._read_shard
    seen = set()
    report.update(shards=0, tensors=0, checkpoint_bytes=0, host_bytes=0, loader=sha(Path(ck.__file__)))

    def read(path, names, wanted, device, cut):
        require(path in files and path not in seen and not cut and set(names) == set(wanted)
                and torch.device(device) == GPU, "Unexpected policy shard request.")
        start = time.monotonic()
        # Only this shard can hold a memory file. Each copy completes before the mapping closes.
        with sequential.local_file(path, files[path]) as source:
            raw = original(source, names, wanted, device="cpu", cut=0)
            for key, value in raw.items():
                require(value.dtype == ck.expected_dtype(config, key), f"Checkpoint dtype changed for {key}.")
            placed = _place(raw, HOST_KEYS, GPU, pin)
            del raw
        seen.add(path)
        report["shards"] += 1
        report["tensors"] += len(placed)
        report["checkpoint_bytes"] += sum(t.nbytes for t in placed.values())
        report["host_bytes"] += sum(t.nbytes for k, t in placed.items() if k in HOST_KEYS)
        cpu.log("Verified shard", path.name, report["shards"], round(time.monotonic() - start, 2), "s")
        return placed

    with patch.object(ck, "_read_shard", read), patch.dict(os.environ, PRAXIS_LOAD_WORKERS="1"):
        yield
    require(seen == set(files) and report["checkpoint_bytes"] == POLICY_BYTES
            and report["host_bytes"] == len(LAYERS) * BANK_BYTES, "Incomplete checkpoint placement.")


class Slot:
    """One immutable host source per layer and one shared GPU destination per matrix."""

    def __init__(self, layer, target):
        self.target = target
        self.weights = [torch.nn.Parameter(torch.empty_like(getattr(layer.routed, field), device=target),
                                           requires_grad=False) for field in FIELDS]
        self.calls = {}
        self.events = []
        self.busy = False
        self.stream = None

    def attach(self, name, layer):
        require(name not in self.calls, "Duplicate staged layer.")
        self.calls[name] = 0
        original = layer.forward
        host = [getattr(layer.routed, field) for field in FIELDS]
        for weight, src in zip(self.weights, host, strict=True):
            require(src.shape == weight.shape and src.dtype == weight.dtype == torch.bfloat16
                    and src.device.type == "cpu" and not src.requires_grad, "Invalid routed bank.")

        @wraps(original)
        def forward(x, **kwargs):
            require(torch.is_inference_mode_enabled() and x.device == self.target and not self.busy,
                    "The shared slot requires sequential inference on its owner device.")
            self.busy = True
            try:
                if self.target.type == "cuda":
                    stream = torch.cuda.current_stream(self.target)
                    if self.stream is None:
                        self.stream = stream
                    require(stream == self.stream, "All staged calls must use the same CUDA stream.")
                    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    begin.record(stream)
                for field, weight, src in zip(FIELDS, self.weights, host, strict=True):
                    weight.copy_(src, non_blocking=src.is_pinned())
                    setattr(layer.routed, field, weight)
                if self.target.type == "cuda":
                    end.record(stream)
                    self.events.append((begin, end))
                result = original(x, **kwargs)
                self.calls[name] += 1
                return result
            finally:
                for field, src in zip(FIELDS, host, strict=True):
                    setattr(layer.routed, field, src)
                self.busy = False

        layer.forward = forward

    def traffic(self):
        count = sum(self.calls.values())
        size = count * sum(t.nbytes for t in self.weights)
        if self.events:
            torch.cuda.synchronize(self.target)
        seconds = sum(a.elapsed_time(b) for a, b in self.events) / 1000
        return dict(calls=count, layers=self.calls.copy(), bytes=size, copy_seconds=seconds,
                    gib_per_second=size / GIB / seconds if seconds else None)


def _attach(policy, pin):
    require(policy.dtype == torch.bfloat16 and not policy.training and
            not any(t.requires_grad for t in policy.parameters()), "Expected a frozen BF16 policy.")
    size, host = 0, set()
    for key, t in policy.state_dict().items():
        size += t.nbytes
        if key in HOST_KEYS:
            require(t.device.type == "cpu" and t.is_pinned() == pin, f"Wrong host placement for {key}.")
            host.add(key)
        else:
            require(t.device == GPU, f"Wrong GPU placement for {key}.")
    require(size == POLICY_BYTES and host == HOST_KEYS, "Invalid placement after strict checkpoint loading.")
    slot = Slot(policy.get_submodule(LAYERS[0]), GPU)
    require(sum(t.nbytes for t in slot.weights) == BANK_BYTES, "Unexpected decoder bank size.")
    for key in LAYERS:
        slot.attach(key, policy.get_submodule(key))
    return slot


def _cache(pipe, prompts):
    from praxis.robot_io import text_encoder_prompt

    for prompt in dict.fromkeys(prompts):
        pipe.encode_text(text_encoder_prompt(prompt))
    pipe.encode_uncond_text()
    require(all(t.device == GPU and t.dtype == torch.bfloat16 and torch.isfinite(t).all().item()
                for t in pipe._text_cache.values()), "Invalid text conditioning.")
    size = sum(t.nbytes for t in pipe.text.model.parameters())

    def missing(_):
        raise RuntimeError("The requested prompt was absent from the declared prompt set.")

    pipe.text.model = None
    pipe.text.encode = missing
    gc.collect()
    torch.cuda.empty_cache()
    return dict(embeddings=len(pipe._text_cache), text_parameter_bytes=size)


@contextmanager
def single_loading(prompts, *, pin=True):
    """Use native sampler settings, a finite prompt cache and one staging slot."""
    prompts = tuple(prompts)
    require(prompts and all(isinstance(x, str) for x in prompts), "Supply the task prompts before loading.")
    original = device.load
    state = SimpleNamespace(pipe=None, cfg=None, slot=None, report=dict(pinned=pin))

    def checked_verify():
        if "hardware" not in state.report:
            state.report["hardware"] = verify()

    @torch.inference_mode()
    def checked_load(root):
        checked_verify()
        require(state.pipe is None, "Use one pipeline per process.")
        start = time.monotonic()
        with _shards(root / "models/praxis-1-droid", state.report, pin):
            pipe, cfg = original(root)
        require(pipe.device == GPU, "The sampler must run on cuda:0.")
        state.report["text"] = _cache(pipe, prompts)
        state.slot = _attach(pipe.policy, pin)
        state.pipe, state.cfg = pipe, cfg
        state.report.update(load_seconds=time.monotonic() - start, slot_bytes=BANK_BYTES,
                            host_after_load=_host(), free_after_load=torch.cuda.mem_get_info(GPU)[0])
        cpu.log("Single GPU placement", state.report)
        require(state.report["free_after_load"] >= 3 * GIB,
                "The sampler needs at least 3 GiB free after staging.")
        return pipe, cfg

    with patch.object(device, "verify", checked_verify), patch.object(device, "load", checked_load):
        yield state


def _prompts(root, archive_only):
    folder = root / "runs/option-b-capture-v2"
    prompts = [json.loads((folder / f"{task}-2000/summary.json").read_text())["prompt"] for task in ORIGINS]
    if not archive_only:
        from placement_loop import environment
        path = folder / "settings.json"
        require(sha(path) == SETTINGS_SHA, "Unexpected simulator settings.")
        with environment(json.loads(path.read_text())["config"], pair.TASK, render=False) as env:
            env.reset(pair.SCENE)
            prompts.append(env.prompt)
    return prompts


def _comparison(out, reference, archive):
    if not reference.is_dir():
        return dict(status="missing", directory=reference.name)
    baseline = pair._archive(reference)
    rows = []
    for i, (a, b) in enumerate(zip(archive["results"], baseline["results"], strict=True)):
        require(a["seed"] == b["seed"] and a["task"] == b["task"] and a["reference"] == b["reference"]
                and "RTX PRO 6000" in b["platform"], "Unexpected RTX reference.")
        with np.load(out / f"call-{i}.npz", allow_pickle=False) as x, \
                np.load(reference / f"call-{i}.npz", allow_pickle=False) as y:
            for key in ("reference", "reference_grip"):
                np.testing.assert_array_equal(x[key], y[key])
            error = 1000 * np.linalg.norm(x["pose"][:, :3] - y["pose"][:, :3], axis=-1)
            rows.append(dict(task=a["task"], exact_pose=bool(np.array_equal(x["pose"], y["pose"])),
                             exact_grip=bool(np.array_equal(x["grip"], y["grip"])),
                             position_mm=float(error.mean()), max_position_mm=float(error.max()),
                             grip_mae=float(np.abs(x["grip"] - y["grip"]).mean())))
    return dict(status="compared", directory=reference.name, results=rows,
                exact=all(r["exact_pose"] and r["exact_grip"] for r in rows))


@torch.inference_mode()
def qualify(root, archive_only=False, pin=True):
    """Run the unchanged archive qualification and a separate live depth-one check."""
    if not archive_only:
        from praxis_sim import gl
        gl.prepare(backend="egl", cache_dir=Path(os.environ["XDG_CACHE_HOME"]))
    job = os.environ["SLURM_JOB_ID"]
    out = root / "runs" / f"praxis-device-{job}"
    require(not out.exists(), "Qualification output already exists.")
    torch.set_num_threads(1)
    torch.manual_seed(81792)
    with single_loading(_prompts(root, archive_only), pin=pin) as state:
        report = state.report
        report.update(job=job, purpose="qualification", code=sha(Path(__file__)),
                      dependencies={m.__name__: sha(Path(m.__file__)) for m in (pair, sequential, device)},
                      completed=False)
        try:
            device.qualify(root)
            report["archive"] = pair._archive(out)
            report["archive_traffic"] = state.slot.traffic()
            require(report["archive"]["repeat"], "The repeated archive call differed.")
            require(all(v == 6 for v in state.slot.calls.values()), "Expected two decoder passes per call.")
            report["rtx"] = _comparison(out, out.parent / REFERENCE, report["archive"])
            cpu.log("Compared RTX archive", report["rtx"], report["archive_traffic"])
            if not archive_only:
                pair._live(state, out, job)
                live = report["live"]
                if live["status"] == "completed":
                    count = 3 + live["calls"] + live["replan"].get("live_calls", 0)
                    require(all(v == 2 * count for v in state.slot.calls.values()), "Missing live bank copies.")
            report["completed"] = archive_only or report["live"]["status"] == "completed"
        except Exception as exc:
            report["error"] = str(exc)
            raise
        finally:
            if out.is_dir():
                if state.slot is not None:
                    report["traffic"] = state.slot.traffic()
                report.update(peak_allocated=torch.cuda.max_memory_allocated(GPU),
                              peak_reserved=torch.cuda.max_memory_reserved(GPU), final_host=_host())
                with (out / "single.json").open("x") as f:
                    json.dump(report, f, indent=2, allow_nan=False)
                    f.write("\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--archive-only", action="store_true")
    parser.add_argument("--pageable", action="store_true", help="Use ordinary host memory for the five banks.")
    args = parser.parse_args()
    qualify(args.root, args.archive_only, pin=not args.pageable)
