"""Collect one held-out shard on the same RTX A6000 backend as small_panel.

Use zero-based parts and identical arguments when resuming after exit 75.
The standard rollout files and protocol stay compatible with the CPU audit.
The device manifest and per-branch digest bind this separate A6000 series.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import cpu_praxis as cpu
import critic_rollouts as cr
import critic_scenes
import small_panel as source_job
from collect_response import SETTINGS_SHA, sha
from pair_device import require
from single_device import single_loading

PANEL = "contact-fresh-a6-v1"
MACHINE = "NVIDIA RTX A6000"
SOURCE_CODE = ("critic_scenes.py", "contact_scenes.py", "response_design.py", "closed_loop.py",
               "praxis_device.py", "placement_loop.py", "CONTACT_TRANSFER.md", "CONTACT_EVALUATION.md")


def _hashes(names):
    return {name: sha(Path(__file__).with_name(name)) for name in names}


def _read(path):
    return json.loads(path.read_text())


def _metadata(path):
    with np.load(path, allow_pickle=False) as z:
        return json.loads(str(z["metadata"]))


def _inputs(root, source, panel, part, total):
    """Verify both generators and regenerate the assigned prompts before inference."""
    require(source_job.WANTED == MACHINE and source.name == "critic-scenes-a6-v1"
            and not source.is_symlink() and not panel.is_symlink(), "Expected isolated A6000 inputs.")
    cfg = source_job.prepare(root)
    require(torch.cuda.device_count() == 1 and torch.cuda.get_device_name(0) == MACHINE,
            "Expose exactly one RTX A6000.")
    schedule = list(critic_scenes.plan())
    fresh = [row for row in schedule if row[0] == "fresh"]
    require(len(schedule) == 132 and len(fresh) == 108, "Unexpected source schedule.")
    device = _read(source / "device.json")
    device_sha = sha(source / "device.json")
    instructions = device["instructions"]
    require(device["machine"] == MACHINE and device["settings"] == SETTINGS_SHA
            and device["scripts"] == _hashes(source_job.PROGRAMS)
            and set(instructions) == {str(i) for _, _, i in schedule},
            "The source backend, generator or prompt inventory changed.")
    src = _read(source / "complete.json")
    require(src["code"] == _hashes(SOURCE_CODE)
            and [(r["role"], r["task"], r["scene"], r["file"]) for r in src["rows"]]
            == [(*row, critic_scenes.filename(*row)) for row in schedule],
            "The generator code or source schedule changed.")
    data = _read(panel / "complete.json")
    require(data["roles"] == ["fresh"] and data["training"] is False
            and data["collector"] == _hashes(("critic_panel.py",))["critic_panel.py"]
            and data["design"] == src["code"]["CONTACT_EVALUATION.md"]
            and data["specification"] == src["code"]["CONTACT_TRANSFER.md"]
            and [r["file"] for r in data["rows"]] == [critic_scenes.filename(*row) for row in fresh],
            "Expected the matched CPU generator and held-out panel.")
    # select_rows verifies both settings, the panel-to-source manifest digest,
    # contact_panel.py, and the assigned input files' individual digests.
    rows, spec = cr.select_rows(source, panel, ["fresh"], part, total)
    assigned = [(r["role"], r["task"], r["scene"]) for r in rows]
    prompts = source_job.prompts(cfg, assigned)
    reports = {}
    for row in rows:
        scene = row["scene"]
        meta = _metadata(source / row["file"])
        require(meta["code"] == src["code"] and meta["scene"] == scene and meta["role"] == "fresh"
                and meta["task"] == row["task"] and meta["seed"] == scene*1000
                and prompts[scene] == instructions[str(scene)] == meta["prompt"],
                "An assigned observation has inconsistent provenance or prompt.")
        job = str(meta["job"])
        require(job.isdecimal(), "Invalid source job.")
        if job not in reports:
            path = source / f"device-{job}.json"
            report = _read(path)
            require(report["hardware"]["name"] == MACHINE and report["pinned"] is True
                    and report["device"] == device_sha, "Source job used a different backend.")
            reports[job] = sha(path)
    tag = dict(machine=MACHINE, pinned=True, source_device=device_sha, source_jobs=reports,
               scripts=_hashes((*source_job.PROGRAMS, "small_rollouts.py", "critic_panel.py")),
               protocol=spec, instructions={str(k): v for k, v in prompts.items()})
    return rows, tag


def _verify_branch(name, meta, rows, tag, digest):
    scene = meta["scene"]
    row = rows[scene]
    level, action = meta["level"], meta["action"]
    require((level, action) in cr.CELLS and name == f"{scene}-{level}-{action}.npz"
            and meta["platform"] == MACHINE and meta["renderer"].split("/")[0] == MACHINE
            and meta["a6_device"] == digest and meta["source"] == row["file"]
            and meta["task"] == row["task"] and meta["role"] == "fresh"
            and meta["prompt"] == tag["instructions"][str(scene)]
            and meta["protocol"] == json.dumps(tag["protocol"], sort_keys=True),
            "A branch belongs to a different device, prompt or shard.")


def _resume(out, rows, tag):
    """Check an interrupted archive under its existing exclusive collector lock."""
    marker = out / "device.json"
    if marker.exists():
        require(_read(marker) == tag, "The shard, device, code or source changed.")
    else:
        require(all(p.name in ("run.lock", "device.partial") for p in out.iterdir()),
                "Refusing to adopt a pre-existing archive without a device manifest.")
        cr.write_json(marker, tag)
    digest = sha(marker)
    by_scene = {r["scene"]: r for r in rows}
    for path in out.glob("*.npz"):
        require(not path.is_symlink(), "Expected an independent local branch file.")
        _verify_branch(path.name, _metadata(path), by_scene, tag, digest)
    progress = out / "progress.json"
    if progress.exists():
        prior = _read(progress)
        require(prior["protocol"] == json.dumps(tag["protocol"], sort_keys=True),
                "The previous progress record has a different protocol.")
        for row in prior["rows"]:
            for item in row["paths"]:
                name = item["file"]
                require(Path(name).name == name and sha(out / name) == item["sha"],
                        "A previously recorded branch changed.")
    return digest


def run(root, part, total=9):
    require(__debug__, "Run the original collector with Python assertions enabled.")
    if not 0 <= part < total <= 108:
        raise ValueError("Use a zero-based part and between 1 and 108 shards.")
    runs = root / "runs"
    source, panel = runs / source_job.FOLDER, runs / PANEL
    out = runs / f"critic-a6-fresh-{part}-v1"
    require(not out.is_symlink(), "The A6000 series requires a distinct output directory.")
    if (out / "complete.json").exists():
        raise FileExistsError(out)
    job = os.environ["SLURM_JOB_ID"]
    require(job.isdecimal(), "Expected a numeric Slurm job ID.")
    rows, tag = _inputs(root, source, panel, part, total)
    by_scene = {r["scene"]: r for r in rows}
    with cr.output_lock(out):
        if (out / "complete.json").exists():
            raise FileExistsError(out)
        digest = _resume(out, rows, tag)
        save, log = cr.save_rollout, cpu.log
        count = 0

        def checked_save(path, meta, data):
            require(path.parent == out and not path.exists(), "Unexpected branch destination.")
            meta["a6_device"] = digest
            _verify_branch(path.name, meta, by_scene, tag, digest)
            save(path, meta, data)

        def status(*args):
            nonlocal count
            if args and args[0] == "Complete":
                count += 1
                if count % len(cr.CELLS) == 0:
                    log("Branches checked", count)
            elif args and args[0] == "Paused":
                log("Paused after checking", count, "branches")
            elif args and args[0] in ("Single GPU preflight", "Single GPU placement", "Verified shard"):
                log(*args)

        def locked(folder):
            require(folder == out, "Unexpected output group.")
            return nullcontext()  # The outer output_lock covers the entire operation.

        with single_loading(tag["instructions"].values()) as state, \
                patch.object(cr, "output_lock", locked), patch.object(cr, "save_rollout", checked_save), \
                patch.object(cpu, "log", status):
            try:
                return cr.run(root, source, panel, out, ["fresh"], shard=part, shards=total)
            finally:
                if state.slot is not None:
                    state.report.update(traffic=state.slot.traffic(), device=digest,
                                        peak_allocated=torch.cuda.max_memory_allocated())
                    cr.write_json(out / f"device-{job}.json", state.report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--part", type=int, required=True)
    p.add_argument("--total", type=int, default=9)
    raise SystemExit(0 if run(**vars(p.parse_args())) is not None else 75)
