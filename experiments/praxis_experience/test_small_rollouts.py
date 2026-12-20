"""Exercise A6000 allocation, resume, status and audit paths with synthetic files."""
from contextlib import contextmanager, nullcontext
import json
import sys
from types import SimpleNamespace as NS

import pytest
import torch

import audit_critic_rollouts as audit
import critic_rollouts as cr
import critic_scenes
import placement_loop
import praxis_device
import small_rollouts as a6


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    """A synthetic full manifest with a single eligible layout in the first shard."""
    runs = tmp_path / "runs"
    src = runs / a6.source_job.FOLDER
    panel = runs / a6.PANEL
    out = runs / "critic-a6-fresh-0-v1"
    settings = runs / "option-b-capture-v2/settings.json"
    for folder in (src, panel, settings.parent):
        folder.mkdir(parents=True)
    cr.write_json(settings, {"config": {}})
    for mod in (a6, cr, audit):
        monkeypatch.setattr(mod, "SETTINGS_SHA", a6.sha(settings))
    monkeypatch.setenv("SLURM_JOB_ID", "101")
    monkeypatch.setenv("SLURM_JOB_END_TIME", "1000")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.delenv("SLURM_JOB_GPUS", raising=False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda idx: a6.MACHINE)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 42)
    monkeypatch.setattr(torch, "manual_seed", lambda n: None)
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(a6.source_job, "prepare", lambda root: {})
    monkeypatch.setattr(a6.source_job, "prompts", lambda cfg, plan: {n: f"task {n}" for r, t, n in plan})
    monkeypatch.setitem(sys.modules, "praxis_sim", NS(gl=NS(prepare=lambda **kw: None)))
    schedule = list(critic_scenes.plan())
    device = dict(machine=a6.MACHINE, settings=a6.SETTINGS_SHA,
                  instructions={str(n): f"task {n}" for r, t, n in schedule},
                  scripts=a6._hashes(a6.source_job.PROGRAMS))
    cr.write_json(src / "device.json", device)
    cr.write_json(src / "device-100.json", dict(device=a6.sha(src / "device.json"),
                  pinned=True, hardware=dict(name=a6.MACHINE)))
    code = a6._hashes(a6.SOURCE_CODE)
    rows, pairs = [], []
    for role, task, scene in schedule:
        file = critic_scenes.filename(role, task, scene)
        meta = dict(job="100", role=role, scene=scene, task=task, seed=scene*1000,
                    code=code, prompt=f"task {scene}")
        cr.save_rollout(src / file, meta, {})
        rows.append(dict(file=file, sha=a6.sha(src/file), role=role, scene=scene, task=task))
        if role == "fresh":
            (panel / file).write_bytes(b"synthetic panel")
            pairs.append(dict(file=file, sha=a6.sha(panel/file)))
    cr.write_json(src / "complete.json", dict(settings=a6.SETTINGS_SHA, code=code, rows=rows))
    cr.write_json(panel / "complete.json", dict(settings=a6.SETTINGS_SHA, rows=pairs, roles=["fresh"],
                  paths=a6.sha(src/"complete.json"), training=False, design=code["CONTACT_EVALUATION.md"],
                  specification=code["CONTACT_TRANSFER.md"], collector=a6._hashes(["critic_panel.py"])["critic_panel.py"],
                  program=a6.sha(a6.Path(cr.__file__).with_name("contact_panel.py"))))
    selected = cr.select_rows(src, panel, ["fresh"], 0, 9)[0]
    sample = selected[0]
    calls, texts = [], []

    @contextmanager
    def loading(prompts):
        texts.append(tuple(prompts))
        yield NS(slot=NS(traffic=lambda: {"calls": len(calls)}), report={})

    def setup(source, panel, row):
        return {}, {}, 21 if row["scene"] == sample["scene"] else None

    def episode(env, scene, label, i, trial, memory, pipe, memo, protocol):
        trial.used = True
        calls.append((trial.level, trial.action))
        a6.cpu.log("call", "private timing")
        return (dict(scene=scene, task=sample["task"], protocol=protocol, prompt=f"task {scene}",
                     platform=a6.MACHINE, renderer=a6.MACHINE + "/PCIe/SSE2"),
                dict(activity=[], estimates=[], frames=[]))

    monkeypatch.setattr(a6, "single_loading", loading)
    monkeypatch.setattr(praxis_device, "verify", lambda: None)
    monkeypatch.setattr(praxis_device, "load", lambda root: (None, {}))
    monkeypatch.setattr(placement_loop, "environment", lambda cfg, task: nullcontext())
    monkeypatch.setattr(cr, "setup", setup)
    monkeypatch.setattr(cr, "seed_memo", lambda *args: {})
    monkeypatch.setattr(cr, "episode", episode)
    monkeypatch.setattr(cr, "check", lambda *a: dict(hit="private hit", retained="private retention"))
    monkeypatch.setattr(cr, "time", NS(time=lambda: 0))
    monkeypatch.setattr(cr, "shutil", NS(disk_usage=lambda path: NS(free=100*1024**3)))
    return NS(root=tmp_path, src=src, panel=panel, out=out, calls=calls, texts=texts, selected=selected)


def test_resume_same_shard_count_only_and_read_only_after_completion(fixture, monkeypatch, capsys):
    f = fixture
    old = (a6.cpu.log, cr.output_lock, cr.save_rollout)
    monkeypatch.setattr(cr.time, "time", lambda: 1000 if f.calls else 0)
    assert a6.run(f.root, 0) is None
    assert f.calls == [cr.CELLS[0]]
    assert not (f.out/"complete.json").exists()
    assert old == (a6.cpu.log, cr.output_lock, cr.save_rollout)
    first = next(f.out.glob("*.npz"))
    digest = a6.sha(first)
    monkeypatch.setenv("SLURM_JOB_ID", "102")
    monkeypatch.setattr(cr.time, "time", lambda: 0)
    result = a6.run(f.root, 0)
    assert f.calls == list(cr.CELLS) and a6.sha(first) == digest
    assert f.texts == [tuple(f"task {r['scene']}" for r in f.selected)]*2
    assert len(result["rows"]) == 12 and len(list(f.out.glob("*.npz"))) == len(cr.CELLS)
    assert a6._metadata(first)["a6_device"] == a6.sha(f.out / "device.json")
    assert json.loads(result["protocol"]) == cr.select_rows(f.src, f.panel, ["fresh"], 0, 9)[1]
    log = capsys.readouterr().out
    assert "Branches checked 12" in log and "private" not in log and "Complete" not in log
    before = {p.name: (p.stat().st_mtime_ns, a6.sha(p)) for p in f.out.iterdir()}
    with pytest.raises(FileExistsError):
        a6.run(f.root, 0)
    assert before == {p.name: (p.stat().st_mtime_ns, a6.sha(p)) for p in f.out.iterdir()}
    # Exercise the original CPU audit's allocation and manifest checks.
    monkeypatch.setattr(audit, "verify_scene", lambda args: args[3])
    verified = audit.run(f.root, f.src, f.panel, f.out, f.root/"audit", workers=1)
    assert verified["rows"] == result["rows"]


@pytest.mark.parametrize("key", ["hardware", "generator", "prompt", "panel", "source_job"])
def test_reject_cross_backend_or_changed_inputs(fixture, monkeypatch, key):
    f = fixture
    if key == "hardware":
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda idx: "NVIDIA RTX PRO 6000")
    elif key == "prompt":
        monkeypatch.setattr(a6.source_job, "prompts", lambda cfg, plan: {n: "wrong" for r, t, n in plan})
    else:
        if key == "generator":
            file = f.src / "device.json"
            data = a6._read(file)
            data["scripts"]["single_device.py"] = "different"
        elif key == "panel":
            file = f.panel / "complete.json"
            data = a6._read(file)
            data["collector"] = "different"
        else:
            file = f.src / "device-100.json"
            data = a6._read(file)
            data["hardware"]["name"] = "CPU"
        cr.write_json(file, data)
    with pytest.raises(RuntimeError):
        a6.run(f.root, 0)
    assert not f.out.exists() and not f.texts


def test_reject_stale_shard_and_tampered_resume(fixture, monkeypatch):
    f = fixture
    monkeypatch.setattr(cr.time, "time", lambda: 1000 if f.calls else 0)
    assert a6.run(f.root, 0) is None
    with pytest.raises(RuntimeError, match="shard"):
        a6.run(f.root, 0, 8)
    file = next(f.out.glob("*.npz"))
    meta = a6._metadata(file)
    meta["platform"] = "CPU"
    cr.save_rollout(file, meta, {})
    with pytest.raises(RuntimeError, match="different device"):
        a6.run(f.root, 0)
    assert len(f.calls) == 1


@pytest.mark.parametrize("part,total", [(-1, 9), (9, 9), (0, 0), (0, 109)])
def test_invalid_parts(tmp_path, part, total):
    with pytest.raises(ValueError):
        a6.run(tmp_path, part, total)
