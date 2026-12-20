"""Collect one grip intervention followed by genuine frozen-Praxis continuation.

Source manifests assign roles. Whole scenes stay together in deterministic shards.
The collection process owns its policy instance and temporarily supplies descriptive
task metadata to placement_loop; simulator task predicates determine every label.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path
import shutil
import time
from unittest.mock import patch

import numpy as np

from collect_response import sha, SETTINGS_SHA
from contact_panel import H, LABELS, LEVELS
from contact_replan import CELLS, Trial, seed_memo, check as check_branch
from contact_tape import first_probe


@dataclass(frozen=True)
class TaskDescription:
    task: str
    prompt: str
    hold: int
    objects: tuple[str, ...]
    scoring: str = "simulator task condition and latched success"


def task_description(env, names):
    return TaskDescription(env.task.name, env.prompt, int(env.task.hold_ticks), tuple(names))


def episode(*args, **kwargs):
    """Use the existing native execution engine for any supported simulator task.

    Trial.select never uses its goal argument. The replacement only supplies
    serializable metadata, avoiding placement_goal.extract's bowl/stack restriction.
    This wrapper runs sequentially in an exclusively owned collector process.
    """
    import placement_loop
    with patch.object(placement_loop, "extract", task_description):
        return placement_loop.episode(*args, **kwargs)


def versions():
    names = ("critic_rollouts.py", "contact_replan.py", "contact_tape.py", "contact_panel.py",
             "placement_loop.py", "placement_goal.py", "placement_control.py", "praxis_device.py",
             "closed_loop.py", "collect_response.py", "response_design.py", "loop_plan.py")
    return {name: sha(Path(__file__).with_name(name)) for name in names}


def select_rows(source, panel, roles, shard=0, shards=1, limit=None):
    """Validate source provenance without consulting any outcome values."""
    if shards < 1 or not 0 <= shard < shards or (limit is not None and limit < 1):
        raise ValueError("Invalid shard or scene limit")
    roles = tuple(sorted(set(roles)))
    if not roles:
        raise ValueError("Choose at least one explicit source role")
    src = json.loads((source/"complete.json").read_text())
    data = json.loads((panel/"complete.json").read_text())
    assert src["settings"] == data["settings"] == SETTINGS_SHA
    assert data["paths"] == sha(source/"complete.json")
    assert data["program"] == sha(Path(__file__).with_name("contact_panel.py"))
    assert set(roles) <= set(data["roles"])
    source_rows = {r["file"]: r for r in src["rows"]}
    assert len(source_rows) == len(src["rows"])
    assert len({r["scene"] for r in src["rows"]}) == len(src["rows"])
    panels = {r["file"]: r for r in data["rows"]}
    assert len(panels) == len(data["rows"])
    wanted = [r for r in src["rows"] if r["role"] in roles]
    assert wanted and all(r["file"] in panels for r in wanted)
    wanted.sort(key=lambda r: (r["role"], r["task"], r["scene"], r["file"]))
    if limit is not None:
        wanted = wanted[:limit]
    selected = wanted[shard::shards]
    rows = []
    for entry in selected:
        assert Path(entry["file"]).name == entry["file"]
        assert sha(source/entry["file"]) == entry["sha"]
        ref = panels[entry["file"]]
        assert sha(panel/ref["file"]) == ref["sha"]
        rows.append(dict(entry, panel_sha=ref["sha"]))
    protocol = dict(format="critic-native-continuation-v1", source=sha(source/"complete.json"),
                    panel=sha(panel/"complete.json"), settings=SETTINGS_SHA, roles=list(roles),
                    shard=shard, shards=shards, limit=limit, total_assigned=len(wanted),
                    cells=[list(c) for c in CELLS], version=versions())
    return rows, protocol


def setup(source, panel, row):
    path = source/row["file"]
    assert sha(path) == row["sha"] and sha(panel/path.name) == row["panel_sha"]
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["metadata"]))
        d = {k: z[k] for k in ("original", "qpos", "qvel", "latent", "images", "inputs", "steps")}
        np.testing.assert_array_equal(z["original"], z["physical"])
    assert (meta["task"], meta["scene"], meta["role"]) == (row["task"], row["scene"], row["role"])
    assert meta["world"] == 0 and meta["method"] == "native"
    with np.load(panel/path.name, allow_pickle=False) as z:
        assert str(z["source"]) == row["sha"]
        assert (str(z["task"]), int(z["scene"])) == (row["task"], row["scene"])
        assert tuple(z["settings"]) == LEVELS and tuple(z["menu"]) == LABELS
        ticks, done, hand, pos, commands = (z[k] for k in
                                         ("tick", "already", "prior_hand", "prior_obj", "requested"))
    assert ticks.tolist() == list(range(21, len(d["original"])-H+1, H))
    trigger = None
    for i, tick in enumerate(ticks):
        if done[i]:
            break
        if first_probe(tick, False, hand[i, -1], pos[i, -1], commands[i, 0]):
            trigger = int(tick)
            break
    return meta, d, trigger


def check(meta, data, parent, original, trigger, level, action):
    result = check_branch(meta, data, parent, original, trigger, level, action)
    assert meta["role"] == parent["role"]
    hit = result["hit"]
    result["success"] = hit is not None
    complete = hit is not None and hit+15 <= len(data["physical"])
    result["continuous_retention"] = bool(data["conditions"][hit:hit+16].all()) if complete else None
    result["late_success"] = bool(hit is not None and not complete)
    return result


def write_json(path, value):
    pending = path.with_suffix(".partial")
    pending.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+"\n")
    pending.replace(path)


def save_rollout(path, meta, data):
    """Replace an interrupted temporary write while holding the output lock."""
    pending = path.with_suffix(".partial")
    with pending.open("wb") as stream:
        np.savez_compressed(stream, metadata=json.dumps(meta, sort_keys=True, allow_nan=False), **data)
    pending.replace(path)


def group_inputs(root, group):
    runs = root/"runs"
    if group == "fit":
        return runs/"contact-scenes-v1", runs/"contact-fit-v1", ["fit", "select"]
    if group == "fresh":
        return runs/"critic-scenes-v1", runs/"contact-fresh-v1", ["fresh"]
    if group == "calibrate":
        return runs/"critic-scenes-v1", runs/"contact-calibrate-v1", ["calibrate"]
    raise ValueError(group)


@contextmanager
def output_lock(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/"run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def run(root, source, panel, output, roles, shard=0, shards=1, limit=None, wall_seconds=None):
    import torch
    import cpu_praxis as cpu
    import praxis_device as device
    from praxis_sim import gl
    from placement_loop import environment

    assigned, spec = select_rows(source, panel, roles, shard, shards, limit)
    protocol = json.dumps(spec, sort_keys=True)
    settings = root/"runs/option-b-capture-v2/settings.json"
    assert sha(settings) == SETTINGS_SHA
    cfg = json.loads(settings.read_text())["config"]
    deadline = float(os.environ.get("SLURM_JOB_END_TIME", "inf"))-75
    if wall_seconds is not None:
        if wall_seconds <= 0:
            raise ValueError("wall-seconds must be positive")
        deadline = min(deadline, time.time()+wall_seconds)
    with output_lock(output):
        manifest = output/"plan.json"
        plan = dict(protocol=spec, assigned=assigned)
        if manifest.exists():
            assert json.loads(manifest.read_text()) == plan
        else:
            write_json(manifest, plan)
        if (output/"complete.json").exists():
            prior = json.loads((output/"complete.json").read_text())
            assert prior["protocol"] == protocol
            assert [(r["role"], r["task"], r["scene"], r["source"]) for r in prior["rows"]] == [
                (r["role"], r["task"], r["scene"], r["file"]) for r in assigned]
            assert all(len(r["paths"]) == (0 if r["tick"] is None else len(CELLS)) for r in prior["rows"])
            assert all(sha(output/p["file"]) == p["sha"] for r in prior["rows"] for p in r["paths"])
            return prior
        torch.set_num_threads(1)
        torch.manual_seed(81792)
        device.verify()
        gl.prepare(backend="egl", cache_dir=Path(os.environ["XDG_CACHE_HOME"]))
        rows = []
        with torch.inference_mode():
            pipe, _ = device.load(root) if assigned else (None, None)
            for entry in assigned:
                parent, original, tick = setup(source, panel, entry)
                record = dict(task=entry["task"], scene=entry["scene"], role=entry["role"],
                              source=entry["file"], tick=tick, paths=[])
                rows.append(record)
                if tick is None:
                    continue
                memo = seed_memo(original, tick)
                with environment(cfg, entry["task"]) as env:
                    for level, action in CELLS:
                        file = output/f"{entry['scene']}-{level}-{action}.npz"
                        if file.exists():
                            with np.load(file, allow_pickle=False) as z:
                                meta = json.loads(str(z["metadata"]))
                                data = {k: z[k] for k in z.files if k != "metadata"}
                        else:
                            if time.time() >= deadline:
                                write_json(output/"progress.json", dict(protocol=protocol, rows=rows, paused=True))
                                cpu.log("Paused", file.name)
                                return None
                            assert shutil.disk_usage(output).free > 10*1024**3
                            chooser = Trial(env, tick, level, action)
                            meta, data = episode(env, entry["scene"], LABELS[action], 0,
                                                 chooser, None, pipe, memo, protocol)
                            assert chooser.used
                            meta.update(shift=tick, level=level, action=action, world=level+2,
                                        settings=[0, LEVELS[level]], source=entry["file"],
                                        source_setting=None, role=entry["role"])
                            for key in ("estimates", "activity", "frames"):
                                data.pop(key)
                            check(meta, data, parent, original, tick, level, action)
                            save_rollout(file, meta, data)
                        assert meta["protocol"] == protocol
                        result = check(meta, data, parent, original, tick, level, action)
                        record["paths"].append(dict(result, file=file.name, sha=sha(file)))
                        cpu.log("Complete", entry["scene"], level, action, result["hit"], result["retained"])
                        write_json(output/"progress.json", dict(protocol=protocol, rows=rows, paused=False))
        result = dict(rows=rows, protocol=protocol, job=os.environ.get("SLURM_JOB_ID"))
        write_json(output/"complete.json", result)
        (output/"progress.json").unlink(missing_ok=True)
        return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--group", choices=("fit", "fresh", "calibrate"), default="fit")
    p.add_argument("--source", type=Path)
    p.add_argument("--panel", type=Path)
    p.add_argument("--roles", nargs="+")
    p.add_argument("--part", "--shard", dest="shard", type=int, default=0)
    p.add_argument("--total", "--shards", dest="shards", type=int, default=1)
    p.add_argument("--limit", type=int, help="Freeze a prefix of the sorted allocation before sharding")
    p.add_argument("--wall-seconds", type=float)
    args = p.parse_args()
    source, panel, roles = group_inputs(args.root, args.group)
    args.source, args.panel, args.roles = args.source or source, args.panel or panel, args.roles or roles
    del args.group
    raise SystemExit(0 if run(**vars(args)) is not None else 75)
