"""Qualify frozen Praxis on two GPUs using host transfers at remote feed-forward layers.

Collectors can enter paired_loading() in their own process before invoking
their existing device setup. Only qualify() reads the calibration archives
and runs the separate simulator check.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from functools import wraps
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import cpu_praxis as cpu
import praxis_device as device
from loop_plan import sha


DEVICES = (torch.device("cuda:0"), torch.device("cuda:1"))
RESERVE = 18 * 1024**3
SCENE = 51290
TASK = "lift_cube"
RELEASES = {
    "64bde7b08d3aee140991490e4edf8dd2a9785a58778f2e38069aa518818b1815": "breadth-r2",
    "5da9beb982dfab6dbcace1801013ae7d735e822b1755fd235293c923c69ad9d8": "local",
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def _route_ffn(module, target):
    """Send the activation and its result through host memory in both directions."""
    original = module.forward
    route = dict(target=str(target), calls=0, bytes=0)

    @wraps(original)
    def forward(x, **kwargs):
        primary = x.device
        context = torch.cuda.device(target) if target.type == "cuda" else nullcontext()
        with context:
            y = original(x.cpu().to(target), **kwargs)
        require(isinstance(y, torch.Tensor), "The remote layer must return one tensor.")
        require(target.type != "cuda" or y.device == target, "The remote layer ran on the wrong GPU.")
        result = y.cpu().to(primary)
        route["calls"] += 1
        route["bytes"] += x.numel() * x.element_size() + y.numel() * y.element_size()
        return result

    forward.host_route = route
    module.forward = forward


def _transfer_check(left, right, dtype):
    # The archive qualification enters inference mode before calling verify.
    with torch.inference_mode(False), torch.enable_grad():
        x = torch.ones((16, 16), device=left, dtype=dtype, requires_grad=True)
        y = x.cpu().to(right)
        z = (y @ y).cpu().to(left)
        z.sum().backward()
        require(torch.all(z == 16).item() and torch.all(x.grad == 32).item(),
                f"The host transfer check failed between {left} and {right} for {dtype}.")


def _grouped_mm(gpu):
    x = torch.randn((48, 128), device=gpu, dtype=torch.bfloat16)
    w = torch.randn((3, 128, 128), device=gpu, dtype=x.dtype).transpose(1, 2)
    ends = torch.tensor([16, 32, 48], device=gpu, dtype=torch.int32)
    got = torch._grouped_mm(x, w, ends)
    expected = torch.cat([a @ b for a, b in zip(x.split(16), w, strict=True)])
    error = float((got.float() - expected.float()).norm() / expected.float().norm())
    require(torch.isfinite(got).all().item() and error < .02, f"Grouped expert check failed on {gpu}.")
    return error


def verify():
    """Test both expert kernels and the transfer path before loading the checkpoint."""
    require(torch.cuda.device_count() == 2, "Expose exactly two CUDA devices to the process.")
    torch.cuda.init()
    require(torch.cuda.current_device() == 0, "Set the primary device to local CUDA index 0.")
    cards = []
    with torch.random.fork_rng(devices=[0, 1]):
        for gpu in DEVICES:
            with torch.cuda.device(gpu):
                prop = torch.cuda.get_device_properties(gpu)
                require(prop.total_memory >= 43 * 1024**3 and prop.major >= 8
                        and torch.cuda.is_bf16_supported(), f"{gpu} requires 43 GiB and BF16 support.")
                cards.append(dict(name=prop.name, memory=prop.total_memory,
                                  capability=[prop.major, prop.minor], grouped_error=_grouped_mm(gpu)))
                cpu.log("Verified", gpu, cards[-1])
    for a, b in (DEVICES, DEVICES[::-1]):
        for dtype in (torch.float32, torch.bfloat16):
            _transfer_check(a, b, dtype)
    return dict(cards=cards, torch=str(torch.__version__), cuda=torch.version.cuda,
                host_transfer=True, primary_reserve=RESERVE)


def _blocks(policy):
    return {f"{tower}.{i}": block for tower in ("encoder", "decoder")
            for i, block in enumerate(getattr(policy.backbone, tower).core.blocks)}


def _placement(policy, devices=DEVICES):
    """Verify actual parameter and buffer ownership against every declared layer."""
    placement = policy.nndl_placement
    owners = placement["ffn_owners"]
    blocks = _blocks(policy)
    require(policy.dtype == torch.bfloat16 and not policy.training and
            not any(p.requires_grad for p in policy.parameters()), "Expected a frozen BF16 policy.")
    require(placement["world_size"] == 2 and set(owners) == set(blocks)
            and set(owners.values()) <= {0, 1} and 1 in owners.values(), "Incomplete paired placement.")
    remote = set()
    for name, block in blocks.items():
        owner = owners[name]
        ffn = block.ffn
        if owner:
            route = getattr(ffn.forward, "host_route", {})
            require(route.get("target") == str(devices[owner]), f"Missing host route for {name}.")
        for tensor in (*ffn.parameters(), *ffn.buffers()):
            require(tensor.device == devices[owner], f"Incorrect owner for {name}.")
            if owner:
                remote.add(id(tensor))
    sizes = [0, 0]
    for tensor in (*policy.parameters(), *policy.buffers()):
        owner = int(id(tensor) in remote)
        require(tensor.device == devices[owner], "A policy tensor lies outside its assigned GPU.")
        sizes[owner] += tensor.numel() * tensor.element_size()
    require(min(sizes) > 0 and sizes == placement["policy_bytes_per_device"],
            "Measured policy memory differs from the placement report.")
    return dict(placement, transfer="host", verified_bytes=sizes)


def _traffic(policy):
    routes = [getattr(b.ffn.forward, "host_route", None) for b in _blocks(policy).values()]
    return {key: sum(r[key] for r in routes if r is not None) for key in ("calls", "bytes")}


@contextmanager
def paired_loading():
    """Keep a collector's ordinary device API and restore it when the scope exits."""
    from nndl_research.correction import distributed

    digest = sha(Path(distributed.__file__))
    require(digest in RELEASES, f"Unrecognized distributed policy loader {digest}.")
    original = device.load
    state = SimpleNamespace(pipe=None, cfg=None, report=dict(distributed=digest, release=RELEASES[digest]))

    def checked_verify():
        if "hardware" not in state.report:
            state.report["hardware"] = verify()

    def checked_load(root):
        checked_verify()
        start = time.monotonic()
        with patch.object(distributed, "_route_ffn", _route_ffn), \
                distributed.sharded_policy_loading(DEVICES, primary_reserve=RESERVE):
            pipe, cfg = original(root)
        require(pipe.device == DEVICES[0], "The pipeline must run on the primary GPU.")
        state.report["policy"] = _placement(pipe.policy)
        state.report["load_seconds"] = time.monotonic() - start
        state.pipe, state.cfg = pipe, cfg
        cpu.log("Verified pair placement", state.report["policy"]["verified_bytes"])
        return pipe, cfg

    with patch.object(device, "verify", checked_verify), patch.object(device, "load", checked_load):
        yield state


def _archive(out):
    data = json.loads((out / "complete.json").read_text())
    tasks = ["peg_in_hole_6mm", "stack_three_blocks", "peg_in_hole_6mm"]
    require([r["task"] for r in data["results"]] == tasks, "Unexpected qualification sequence.")
    for i, row in enumerate(data["results"]):
        with np.load(out / f"call-{i}.npz", allow_pickle=False) as v:
            row["exact_pose"] = bool(np.array_equal(v["pose"], v["reference"]))
            row["exact_grip"] = bool(np.array_equal(v["grip"], v["reference_grip"]))
    return data


def _time_left():
    return float(os.environ.get("SLURM_JOB_END_TIME", "inf")) - time.time()


def _replan(env, pipe, parent, data):
    """Change the first 12-step grip and verify the next live policy call."""
    from contact_replan import Trial, check, seed_memo
    from critic_rollouts import episode

    tick, level, action = 21, 0, 1
    memo = seed_memo(data, tick)
    require(len(memo) == 2, "Expected two complete shared calls before the changed observation.")
    trial = Trial(env, tick, level, action)
    start = time.monotonic()
    meta, branch = episode(env, SCENE, "closure", 0, trial, None, pipe, memo, "pair-qualification")
    meta.update(shift=tick, level=level, action=action)
    check(meta, branch, parent, data, tick, level, action)
    times = branch["timing"]
    require(trial.used and meta["first_change"] is not None and len(times) > 2
            and times[:2, 2].all() and not times[2:, 2].any(),
            "The intervention must lead to a new policy call after the common prefix.")
    return dict(seconds=time.monotonic() - start, steps=len(branch["physical"]),
                changed_at=meta["first_change"], cached=2, live_calls=len(times) - 2,
                policy_seconds=float(times[2:, 0].sum()), summary=meta["summary"])


def _live(state, out, job):
    from contact_scenes import record
    from placement_loop import environment

    report = state.report
    warm = max(v["seconds"] for v in report["archive"]["results"][1:])
    report["live"] = dict(task=TASK, scene=SCENE, status="pending")
    live = report["live"]
    with environment(state.cfg, TASK) as env, TemporaryDirectory(dir=out) as scratch:
        calls = 1 + (env.max_ticks - 21 + 23) // 24
        if _time_left() < 45. + 2. * calls * warm:
            live["status"] = "skipped_time"
            return
        initial = env.reset(SCENE)
        require(np.std(initial.exterior) > 1. and np.std(initial.wrist) > 1., "Invalid live cameras.")
        file = Path(scratch) / "qualification.npz"
        start = time.monotonic()
        n = record(env, state.pipe, "qualification", TASK, SCENE, file, report["code"], job)
        with np.load(file, allow_pickle=False) as z:
            parent = json.loads(str(z["metadata"]))
            data = {k: z[k] for k in ("original", "qpos", "qvel", "inputs", "latent", "steps", "images")}
            np.testing.assert_array_equal(z["physical"], data["original"])
        duration = time.monotonic() - start
        require(parent["role"] == "qualification" and parent["scene"] == SCENE and n == len(data["original"])
                and np.isfinite(data["original"]).all(), "Invalid simulator qualification.")
        live.update(status="completed", seconds=duration, steps=n, calls=len(data["steps"]),
                    renderer=env.cameras.renderer, summary=parent["summary"])
        cpu.log("Timed live rollout", live)
        if _time_left() < 45. + 1.5 * duration:
            live["replan"] = dict(status="skipped_time")
        elif n < 45:
            live["replan"] = dict(status="short_prefix")
        else:
            live["replan"] = dict(status="completed", **_replan(env, state.pipe, parent, data))
            cpu.log("Timed changed branch", live["replan"])


@torch.inference_mode()
def qualify(root, archive_only=False):
    """Run the standard archive comparison once and reuse its policy on an excluded scene."""
    if not archive_only:
        from praxis_sim import gl
        gl.prepare(backend="egl", cache_dir=Path(os.environ["XDG_CACHE_HOME"]))
    job = os.environ["SLURM_JOB_ID"]
    out = root / "runs" / f"praxis-device-{job}"
    torch.set_num_threads(1)
    torch.manual_seed(81792)
    with paired_loading() as state:
        device.qualify(root)
        report = state.report
        report.update(job=job, code=sha(Path(__file__)), archive=_archive(out),
                      purpose="qualification", archive_traffic=_traffic(state.pipe.policy))
        try:
            require(report["archive_traffic"]["calls"] > 0, "The archive bypassed the host routes.")
            require(report["archive"]["repeat"], "The repeated qualification call differed.")
            if not archive_only:
                _live(state, out, job)
            report["completed"] = True
        except Exception as exc:
            report.update(completed=False, error=str(exc))
            raise
        finally:
            report["traffic"] = _traffic(state.pipe.policy)
            report["peak_allocated"] = [torch.cuda.max_memory_allocated(d) for d in DEVICES]
            report["peak_reserved"] = [torch.cuda.max_memory_reserved(d) for d in DEVICES]
            with (out / "pair.json").open("x") as f:
                json.dump(report, f, indent=2, allow_nan=False)
                f.write("\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--archive-only", action="store_true")
    args = parser.parse_args()
    qualify(args.root, args.archive_only)
