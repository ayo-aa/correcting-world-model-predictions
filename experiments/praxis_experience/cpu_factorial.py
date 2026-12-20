"""Measure predicted and actual video differences under independently varied noise.

At each observation we sample the same two video seeds crossed with the same
two action seeds. A fifth draw repeats the first one. Execute each sampled
command sequence from the same state. Compare predicted frame i to the
observations before and after executing row i. Only the original action advances
the policy's history. Additional branches receive no further model calls.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
from unittest.mock import patch

import numpy as np

import cpu_praxis as cpu
import praxis_factorial as split
from loop_plan import SETTINGS_SHA, sha
from software_views import prepare, simulation

FRAMES = (3, 9, 15, 21)
READS = tuple(j+t for j in FRAMES for t in (0, 1))
CODE = ("cpu_factorial.py", "praxis_factorial.py", "cpu_praxis.py", "loop_plan.py",
        "calibration_map.py", "software_views.py")


def design():
    return dict(settings=SETTINGS_SHA, tasks=split.task_order(), layouts=split.SEEDS,
                calls=split.CALLS, cells=split.CELLS, frames=FRAMES, readings=READS,
                actions="Change only the requested random draws and keep the prepared context fixed.",
                primary="Pair frame i with the pre-action observation at tick i as in executed_clip.",
                sensitivity="Also score the observation after command i, as in the simulator display.",
                assessment="Within each common history, pair imagined differences with actual changes. "
                           "Report both cameras and both randomization factors separately.",
                baseline="Predict zero difference, then fit a command-only predictor on other tasks.",
                sources={n: sha(Path(__file__).with_name(n)) for n in CODE})


def freeze(folder):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/"protocol.json"
    text = json.dumps(design(), indent=2, sort_keys=True)+"\n"
    if not path.exists():
        temp = folder/("protocol-"+os.environ.get("SLURM_JOB_ID", "local")+".tmp")
        temp.write_text(text)
        temp.replace(path)
    if text != path.read_text():
        raise ValueError("Changed sampling protocol")
    return sha(path)


def filename(task, seed, i):
    return f"{task}-{seed}-{i}.npz"


def record(env, seed, prefix, start, commands, history, check, camera):
    """Render both time alignments. Restore the original world as the final branch."""
    k = len(prefix)
    assert k in (69, 93) and env.tick_count == k
    assert commands.shape == (5, 24, 13)
    original_step = env.step
    renderer = env.cameras
    rows = [None]*len(commands)
    for cell in (1, 2, 3, 4, 0):
        observations = []
        hand = []
        def advance(pose, grip):
            env.cameras = None
            t = env.tick_count+1-k
            if t > 0 and (cell == 0 or t in READS):
                env.cameras = renderer
            obs = original_step(pose, grip)
            if t >= 0:
                hand.append(obs.ee_pose.copy())
            if t > 0 and (cell == 0 or t in READS):
                check(obs)
                if cell == 0:
                    history.push(obs)
                if t in READS:
                    observations.append(obs)
            return obs
        try:
            env.cameras = None
            with patch.object(env, "step", advance):
                physics, end = split.replay(env, seed, prefix, start, commands[cell])
        finally:
            env.cameras = renderer
        assert len(hand) == 25
        assert tuple(o.tick-k for o in observations) == READS
        assert env.tick_count == k+24
        tiles = camera(observations)
        rows[cell] = dict(**physics, hand=np.stack(hand), observed=tiles, final=split.digest(end))
    if check.bad_ticks:
        raise ValueError("Unusable camera")
    assert rows[0]["final"] == split.digest(split.state(env))
    assert history.latest.tick == env.tick_count
    return {name: np.stack([r[name] for r in rows]) for name in rows[0]}


def run_case(pipe, env, task, seed, out, protocol, end):
    from praxis.sim.loop import FrameCheck, History
    from praxis import single_arm
    base = 1000*seed
    obs = env.reset(seed)
    hist, check = History(), FrameCheck()
    hist.push(obs)
    check(obs)
    session = pipe.session(prompt=env.prompt, seed=base, max_context_chunks=1, exec_horizon=24,
                           control_mode="droid_impedance", skip_last_video=False)
    session.overlap_expert = session.pair_cfg = False

    def camera(rows):
        tol = session.state.aspect_tol
        a = single_arm.tile_clip(np.stack([o.exterior for o in rows]), np.stack([o.wrist for o in rows]),
            224, 416, single_arm.ASPECT_TOL if tol is None else tol, antialias=session.state.antialias)
        result = a[0].permute(1, 2, 3, 0).byte().contiguous().numpy()
        assert result.shape == (len(rows), 224, 832, 3)
        return result

    prefix = []
    for i in range(max(split.CALLS)+1):
        if time.time()+300. > end or shutil.disk_usage(out).free < 9*1024**3:
            return False
        before = time.monotonic()
        assert session.state.chunk_index == i
        if i not in split.CALLS:
            result = session.step(hist.obs_dict())
            cmd = np.column_stack(single_arm.wire_to_arrays(result.commands))
            assert len(cmd) == (24 if i else 21) and result.seed == base+i
            for row in cmd:
                obs = env.step(row[:12], float(row[12]))
                check(obs)
                hist.push(obs)
            del result
        else:
            start = split.state(env)
            current = camera([hist.latest])[0]
            with patch.object(split, "INDICES", FRAMES):
                sample = split.sample(session, hist)
            assert sample["depth"] == 1 and sample["sample_seed"] == base+i
            cmd = sample["commands"][0]
            physical = record(env, seed, prefix, start, sample["commands"], hist, check, camera)
            assert physical["observed"].shape == (5, len(READS), 224, 832, 3)
            assert sample["imagined"].shape == (5, len(FRAMES), 224, 832, 3)
            meta = dict(task=task, scene=seed, call=i, prompt=env.prompt, offset=len(prefix),
                        protocol=protocol, initial=split.digest(start), job=os.environ["SLURM_JOB_ID"],
                        renderer=env.cameras.renderer, antialias=bool(session.state.antialias))
            path = out/filename(task, seed, i)
            if path.exists():
                with np.load(path, allow_pickle=False) as f:
                    if json.loads(str(f["metadata"]))["initial"] != meta["initial"]:
                        raise ValueError("Resume failed to recover the same state")
                    for k, v in dict(**sample, **physical).items():
                        np.testing.assert_array_equal(f[k], v)
            else:
                tmp = path.with_suffix("."+meta["job"]+".partial")
                with tmp.open("xb") as f:
                    np.savez_compressed(f, metadata=json.dumps(meta, sort_keys=True), **physical, **sample,
                        initial_camera=current, initial=start, prefix=np.stack(prefix),
                        objects=split.names_for(env), frames=FRAMES, readings=READS, cells=split.CELLS)
                tmp.replace(path)
            cpu.log("Wrote", path.name, "MiB", round(path.stat().st_size/1024**2, 1))
        prefix.extend(cmd)
        assert len(prefix) == env.tick_count == 21+24*i and not check.bad_ticks
        cpu.log(task, seed, "call", i, "s", round(time.monotonic()-before, 1))
    return True


def run(root, out, numbers, end):
    if os.environ.get("SLURM_JOB_GPUS"):
        raise ValueError("CPU jobs only")
    if shutil.disk_usage(root).free < 12*1024**3 or shutil.disk_usage("/tmp").free < 2*1024**3:
        raise OSError("Check free space")
    settings = root/"runs/option-b-capture-v2/settings.json"
    if sha(settings) != SETTINGS_SHA:
        raise ValueError("Unexpected configuration")
    cfg = json.loads(settings.read_text())["config"]
    with tempfile.TemporaryDirectory(prefix="px-cross-", dir="/tmp") as cache:
        os.environ["TORCH_COMPILE_DISABLE"] = "1"
        prepare(Path(cache), 4)
        cpu.configure(Path(cache), int(os.environ["SLURM_CPUS_PER_TASK"]))
        import torch
        protocol = freeze(out)
        order = [(t, s) for s in split.SEEDS for t in split.task_order()]
        assert len(numbers) == len(set(numbers)) and min(numbers) >= 0 and max(numbers) < len(order)
        todo = [(t, s) for i in numbers for t, s in [order[i]]
                if not all((out/filename(t, s, k)).exists() for k in split.CALLS)]
        cpu.log("Protocol", protocol, "pending", todo)
        if not todo:
            return
        cpu.validate()
        with torch.inference_mode(), cpu.reference(pretiled=False):
            pipe = cpu.load(root, cfg)
            for task, seed in todo:
                if time.time()+380 > end:
                    break
                with simulation(cfg, task) as env:
                    cpu.log("Starting", task, seed, env.cameras.renderer)
                    if not run_case(pipe, env, task, seed, out, protocol, end):
                        return


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--numbers", type=int, nargs="+", required=True)
    a = p.parse_args()
    run(a.root, a.out, a.numbers, int(os.environ["SLURM_JOB_END_TIME"])-120)
