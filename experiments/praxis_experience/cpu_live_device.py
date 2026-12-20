"""Qualify fresh CPU Praxis continuations after a change to finger commands.

Run once per process. The pilot uses an excluded lift scene and a short deadline.
For a separate CPU series, call collect() with CPU source, panel and output names.
Every CPU panel must derive from its own CPU scenes through contact_panel.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, ExitStack
import json
import os
from pathlib import Path
import tempfile
import time
from unittest.mock import patch

import numpy as np

import cpu_praxis as cpu
from loop_plan import SETTINGS_SHA, sha
from sequential_weights import stage
import software_views

TASK, SCENE, ROLE = "lift_cube", 51290, "qualification"
START, REPLAN, END = 21, 45, 69
BACKEND = "praxis-cpu-reference-software-v1"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def _settings(root):
    path = root / "runs/option-b-capture-v2/settings.json"
    require(sha(path) == SETTINGS_SHA, "The recorded sampler or simulator settings changed.")
    return json.loads(path.read_text())["config"]


def _versions():
    from critic_rollouts import versions
    files = ("cpu_live_device.py", "cpu_praxis.py", "sequential_weights.py",
             "software_views.py", "contact_scenes.py")
    return {**versions(), **{name: sha(Path(__file__).with_name(name)) for name in files}}


@contextmanager
def cpu_loading(root, threads=40, render_threads=4):
    """Configure a dedicated process before importing any collectors or MuJoCo.

    The context yields the same lazy loader that the collectors call. CPU and EGL
    initialization affect the whole process, including PyTorch interop settings.
    """
    require(__debug__, "Enable Python assertions for the original collectors.")
    require(not any(os.environ.get(k) for k in ("SLURM_JOB_GPUS", "SLURM_STEP_GPUS")),
            "A CPU-only allocation is required.")
    require(1 <= render_threads <= threads <= int(os.environ.get("SLURM_CPUS_PER_TASK", threads)),
            "Check the requested thread counts against the CPU allocation.")
    cfg = _settings(root)
    with tempfile.TemporaryDirectory(prefix="praxis-cpu-live-", dir="/tmp") as tmp, \
            patch.dict(os.environ, TORCH_COMPILE_DISABLE="1"), ExitStack() as scope:
        software_views.prepare(Path(tmp), threads=render_threads)
        cpu.configure(Path(tmp), threads)
        import torch
        import praxis_device as device
        import placement_loop
        from praxis_sim import gl

        def verify():
            require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and
                    not torch.cuda.is_initialized() and not torch.cuda.is_available(),
                    "The policy requires an isolated CPU process.")
            # The existing GPU collectors reset this value to one at startup.
            if torch.get_num_threads() != threads:
                torch.set_num_threads(threads)

        def prepare(*, backend, cache_dir):
            require(backend == "egl" and os.environ.get("LIBGL_ALWAYS_SOFTWARE") == "1"
                    and os.environ.get("GALLIUM_DRIVER") == "llvmpipe",
                    "The collector must retain software EGL.")

        verify()
        cpu.validate()
        torch.manual_seed(81792)
        scope.enter_context(torch.inference_mode())
        scope.enter_context(cpu.reference(pretiled=False))
        from praxis import single_arm
        scope.enter_context(patch.object(single_arm, "TILE_U8_PINNED", False))
        pipe = None

        def load(path):
            nonlocal pipe
            verify()
            require(Path(path).resolve() == root.resolve(), "The model root changed.")
            if pipe is None:
                with stage(root / "models/praxis-1-droid"):
                    candidate = cpu.load(root, cfg)
                require(candidate.device.type == "cpu" and candidate.embodiment == "single_arm",
                        "The loader returned an unexpected policy.")
                pipe = candidate
            return pipe, cfg

        scope.enter_context(patch.object(gl, "prepare", prepare))
        scope.enter_context(patch.object(placement_loop, "environment", software_views.simulation))
        scope.enter_context(patch.object(device, "verify", verify))
        scope.enter_context(patch.object(device, "load", load))
        yield load
        verify()


def _cpu_folder(root, name):
    if not isinstance(name, str) or not name.startswith("cpu-") or Path(name).name != name:
        raise ValueError("Use a distinct cpu- prefixed folder under runs.")
    folder = root / "runs" / name
    if folder.is_symlink():
        raise ValueError("Each CPU group requires a dedicated folder.")
    return folder


def collect(root, collector, output, *, source=None, panel=None, threads=40, render_threads=4, **options):
    """Run critic_scenes, critic_rollouts or timing_live with explicit CPU groups.

    Folder arguments are names under runs. Pass the original run() options by
    keyword. The upstream collector checks the panel against its source manifest.
    """
    if collector not in ("critic_scenes", "critic_rollouts", "timing_live"):
        raise ValueError("Unknown CPU collector.")
    out = _cpu_folder(root, output)
    if collector == "critic_scenes":
        if source is not None or panel is not None or options:
            raise ValueError("Scene collection takes only an output group.")
        args = (root, output)
    else:
        src, data = _cpu_folder(root, source), _cpu_folder(root, panel)
        if len({src, data, out}) != 3:
            raise ValueError("Separate source, panel and result groups.")
        args = (root, src, data, out)
    with cpu_loading(root, threads, render_threads):
        import importlib
        module = importlib.import_module(collector)
        spec = dict(backend=BACKEND, settings=SETTINGS_SHA, threads=threads,
                    render_threads=render_threads, code=_versions())
        if collector != "critic_scenes":
            require(json.loads((src / "cpu.json").read_text()) == dict(spec, collector="critic_scenes"),
                    "The original episodes require the same CPU configuration.")
        marker = out / "cpu.json"
        tag = dict(spec, collector=collector)
        if out.exists():
            require(marker.is_file() and json.loads(marker.read_text()) == tag,
                    "The output folder belongs to a different collector or backend.")
        else:
            out.mkdir()
            with marker.open("x") as f:
                json.dump(tag, f, sort_keys=True, indent=2)
        return module.run(*args, **options)


def _branch(env, pipe, parent, data, action):
    """Independently replay only the first two native calls, then sample anew."""
    from closed_loop import array_hash
    import critic_rollouts as cr

    memo = cr.seed_memo(data, START)
    shared = list(memo)
    require(len(shared) == 2, "The original commands must cover both shared calls.")
    expected = array_hash(shared[-1], str(data["inputs"][2]))
    trial = cr.Trial(env, START, 0, action)
    meta, d = cr.episode(env, SCENE, cr.LABELS[action], 0, trial, None, pipe, memo, BACKEND)
    meta.update(role=ROLE, shift=START, level=0, action=action, source="native.npz", source_setting=None)
    cr.check(meta, d, parent, data, START, 0, action)
    require(meta["platform"] == "CPU" and trial.used and len(d["physical"]) > REPLAN,
            "Expected a CPU continuation at tick 45.")
    np.testing.assert_array_equal(d["timing"][:, 2], [1, 1, 0])
    np.testing.assert_array_equal(d["prefix"][:2], shared)
    require(list(memo) == list(d["prefix"]), "Unexpected memo history.")
    np.testing.assert_array_equal(d["original"][:REPLAN], data["original"][:REPLAN])
    if action:
        changed = meta["first_change"]
        require(changed is not None and START < changed < START + cr.H and
                d["prefix"][2] != expected, "The grip edit must change the policy observation.")
        require(not np.array_equal(d["qpos"][:REPLAN+1], data["qpos"][:REPLAN+1]),
                "The changed grip never affected simulator state.")
    else:
        require(meta["first_change"] is None and d["prefix"][2] == expected,
                "The unchanged replay produced a different observation.")
        for key in ("qpos", "qvel", "images", "latent", "original"):
            np.testing.assert_array_equal(d[key], data[key])
    times = d["timing"]
    report = dict(action=action, first_change=meta["first_change"], steps=len(d["physical"]),
                  cached=2, live_calls=1, tick=REPLAN, depth=1, seed=SCENE*1000+2,
                  history=str(d["prefix"][2]), policy_seconds=float(times[2, 0]),
                  replay_seconds=float(times[:2, 0].sum()), simulation_seconds=float(times[:, 1].sum()))
    cpu.log("CPU continuation", report)
    return report, meta, d


def _pilot(env, pipe, out, code, job):
    from contact_scenes import record
    from critic_rollouts import save_rollout

    initial = env.reset(SCENE)
    require(np.std(initial.exterior) > 1 and np.std(initial.wrist) > 1, "Invalid live cameras.")
    require(env.max_ticks == END, "Check the shortened qualification deadline.")
    file = out / "native.npz"
    start = time.monotonic()
    n = record(env, pipe, ROLE, TASK, SCENE, file, code, job)
    elapsed = time.monotonic() - start
    with np.load(file, allow_pickle=False) as z:
        parent = json.loads(str(z["metadata"]))
        data = {k: z[k] for k in ("original", "qpos", "qvel", "latent", "images", "steps", "inputs")}
        np.testing.assert_array_equal(z["physical"], data["original"])
    require(REPLAN < n <= END and n == len(data["original"]) and parent["scene"] == SCENE
            and parent["role"] == ROLE and parent["task"] == TASK, "Invalid qualification scene.")
    seed = SCENE * 1000
    np.testing.assert_array_equal(data["steps"], [[0, 21, 0, seed], [21, 24, 1, seed+1],
                                                  [45, n-45, 1, seed+2]])
    cpu.log("CPU native", n, "ticks", elapsed, "seconds")
    branch, meta, d = _branch(env, pipe, parent, data, 1)
    save_rollout(out / "closure.npz", meta, d)
    # A native replay also checks whether replaying the latent prefix reproduces
    # the state of a session that sampled every earlier command itself.
    control, _, _ = _branch(env, pipe, parent, data, 0)
    repeat, _, again = _branch(env, pipe, parent, data, 1)
    for key in ("prefix", "latent", "images", "qpos", "qvel", "original", "physical"):
        np.testing.assert_array_equal(d[key], again[key])
    stop = min(n, len(d["physical"]))
    delta = d["original"][REPLAN:stop] - data["original"][REPLAN:stop]
    return dict(task=TASK, scene=SCENE, renderer=env.cameras.renderer, deadline=END,
                native_seconds=elapsed, native_steps=n, native_calls=3, total_live_calls=6,
                closure=branch, native_replay=control, closure_repeat=repeat, exact_repeat=True,
                changed_frame_elements=int(np.count_nonzero(d["images"][2] != data["images"][2])),
                changed_latent=bool(np.any(d["latent"][2] != data["latent"][2])),
                compared_commands=len(delta),
                position_mm=float(np.linalg.norm(delta[:, :3], axis=1).mean()*1000),
                grip_mae=float(np.abs(delta[:, 12]).mean()))


def run(root, threads=40, render_threads=4):
    job = os.environ["SLURM_JOB_ID"]
    require(job.isdigit(), "Expected the numeric ID of a CPU job.")
    out = root / "runs" / f"praxis-cpu-live-{job}"
    out.mkdir()
    begin = time.monotonic()
    with cpu_loading(root, threads, render_threads) as load:
        import torch
        from placement_loop import environment
        from praxis_sim.scene import CONTROL_HZ
        from critic_rollouts import write_json
        code = _versions()
        pipe, cfg = load(root)
        load_seconds = time.monotonic() - begin
        with environment(cfg, TASK) as env, patch.object(env.task.cfg, "time_limit_s", END / CONTROL_HZ):
            cpu.log("CPU renderer", env.cameras.renderer)
            report = _pilot(env, pipe, out, code, job)
        report.update(backend=BACKEND, threads=torch.get_num_threads(), render_threads=render_threads,
                      torch=str(torch.__version__), settings=SETTINGS_SHA, job=job, code=code,
                      startup_seconds=load_seconds, seconds=time.monotonic()-begin,
                      files={p.name: sha(p) for p in out.glob("*.npz")})
    write_json(out / "complete.json", report)
    cpu.log("Qualified CPU execution on excluded scene", SCENE, out)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--threads", type=int, default=40)
    parser.add_argument("--render-threads", type=int, default=4)
    run(**vars(parser.parse_args()))
