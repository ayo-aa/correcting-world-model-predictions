"""Synthetic checks for the blinded development collector adapter."""
from contextlib import nullcontext
from copy import deepcopy
import json
from pathlib import Path

import pytest

import drive_unseen as d


@pytest.fixture
def manifest_bank(monkeypatch):
    runs = Path("/virtual/runs")
    source, panel = runs/"contact-scenes-v1", runs/"contact-test-v1"
    digest = lambda path: "sha:"+str(path)
    rows = [dict(role=r, task=t, scene=s, file=d.opening.filename(r, t, s),
                 sha=digest(source/d.opening.filename(r, t, s))) for r, t, s in d.opening.plan()]
    src = dict(settings=d.opening.SETTINGS_SHA, rows=rows,
               code={"contact_scenes.py": digest(Path(d.__file__).with_name("contact_scenes.py"))})
    data = dict(settings=d.opening.SETTINGS_SHA, paths=digest(source/"complete.json"),
                roles=["test"], training=False,
                program=digest(Path(d.__file__).with_name("contact_panel.py")),
                collector=digest(Path(d.__file__).with_name("contact_branches.py")),
                rows=[dict(file=r["file"], sha=digest(panel/r["file"])) for r in rows if r["role"] == "test"])
    docs = {str(source/"complete.json"): src, str(panel/"complete.json"): data}
    monkeypatch.setattr(Path, "read_text", lambda path, *a, **kw: json.dumps(docs[str(path)]))
    monkeypatch.setattr(d.opening, "sha", digest)
    def forbidden(*args, **kwargs):
        raise AssertionError("Allocation must read provenance without opening outcome arrays")
    monkeypatch.setattr(d.opening.np, "load", forbidden)
    return runs, src, data


@pytest.mark.parametrize("total", [1, 4, 9, 60])
def test_exact_original_54_layouts_form_disjoint_shards(manifest_bank, total):
    runs, _, _ = manifest_bank
    all_rows = []
    for part in range(total):
        rows, protocol = d.jobs(runs, part, total)
        all_rows.extend(rows)
        assert protocol["roles"] == ["test"] and protocol["assigned_count"] == 54
        assert (protocol["part"], protocol["total"]) == (part, total)
        assert protocol["friction_multiplier"] == 1.
        assert protocol["delays"] == list(d.opening.DELAYS)
        assert protocol["regimes"] == [list(r) for r in d.opening.REGIMES]
        assert "opening_probe.py" in protocol["version"] and "drive_unseen.py" in protocol["version"]
    assert len(all_rows) == len({r["scene"] for r in all_rows}) == 54
    assert {r["role"] for r in all_rows} == {"test"}
    assert {r["panel"] for r in all_rows} == {"contact-test-v1"}


@pytest.mark.parametrize("field,value", [("roles", ["fresh"]), ("training", True),
                                          ("paths", "bad"), ("program", "bad"),
                                          ("collector", "bad"), ("settings", "bad")])
def test_changed_panel_provenance_is_rejected(manifest_bank, field, value):
    runs, _, panel = manifest_bank
    panel[field] = value
    with pytest.raises(AssertionError):
        d.jobs(runs)


def test_duplicate_or_foreign_source_layout_is_rejected(manifest_bank):
    runs, source, _ = manifest_bank
    row = next(r for r in source["rows"] if r["role"] == "test")
    source["rows"].append(deepcopy(row))
    with pytest.raises(AssertionError):
        d.jobs(runs)


def test_panel_file_digest_is_required(manifest_bank):
    runs, _, panel = manifest_bank
    panel["rows"][0]["sha"] = "bad"
    with pytest.raises(AssertionError):
        d.jobs(runs)


def test_source_file_digest_is_required(manifest_bank):
    runs, source, _ = manifest_bank
    next(r for r in source["rows"] if r["role"] == "test")["sha"] = "bad"
    with pytest.raises(AssertionError):
        d.jobs(runs)


def test_original_collector_code_digest_is_required(manifest_bank):
    runs, source, _ = manifest_bank
    source["code"]["contact_scenes.py"] = "bad"
    with pytest.raises(AssertionError):
        d.jobs(runs)


@pytest.mark.parametrize("part,total", [(-1, 1), (1, 1), (0, 0)])
def test_invalid_shard_rejected_before_reading_files(part, total):
    with pytest.raises(ValueError):
        d.jobs(Path("/nonexistent"), part, total)


@pytest.mark.parametrize("fail", [False, True])
def test_worker_role_admission_is_scoped_and_preserves_original_dispatch(monkeypatch, fail):
    before = d.opening.ROLES
    entry = dict(role="test", panel="contact-test-v1")
    protocol = dict(roles=["test"])
    job = ({}, Path("/virtual/runs"), Path("/virtual/output"), entry, protocol)
    calls = []
    def collector(arg):
        assert arg is job and d.opening.ROLES == ("test",)
        calls.append(arg)
        if fail:
            raise RuntimeError("Replay failed")
        return {"done": True}
    monkeypatch.setattr(d.opening, "worker", collector)
    if fail:
        with pytest.raises(RuntimeError, match="Replay failed"):
            d.worker(job)
    else:
        assert d.worker(job) == {"done": True}
    assert d.opening.ROLES == before and len(calls) == 1


@pytest.mark.parametrize("role,panel", [("fit", "contact-test-v1"), ("fresh", "contact-fresh-v1"),
                                       ("test", "contact-fresh-v1")])
def test_worker_rejects_other_sources_before_execution(monkeypatch, role, panel):
    def forbidden(*args):
        raise RuntimeError("Collector must not execute")
    monkeypatch.setattr(d.opening, "worker", forbidden)
    with pytest.raises(AssertionError):
        d.worker(({}, Path("runs"), Path("output"), dict(role=role, panel=panel), dict(roles=["test"])))


def test_resume_reuses_validated_files_and_rejects_changed_plan(monkeypatch):
    runs, dest, settings = Path("/virtual/runs"), Path("/virtual/output"), Path("/virtual/settings")
    entries = [dict(file=f"test-{n}.npz", scene=n, role="test", panel="contact-test-v1") for n in (1, 2)]
    protocol = dict(format="fixture", roles=["test"], part=0, total=1)
    docs = {str(settings): dict(config={})}
    files = set()
    calls = []
    monkeypatch.delenv("SLURM_JOB_GPUS", raising=False)
    monkeypatch.setattr(d.opening, "sha", lambda path: d.opening.SETTINGS_SHA)
    monkeypatch.setattr(d, "jobs", lambda *args: (deepcopy(entries), deepcopy(protocol)))
    monkeypatch.setattr(Path, "exists", lambda path: str(path) in docs or str(path) in files)
    monkeypatch.setattr(Path, "read_text", lambda path, *a, **kw: json.dumps(docs[str(path)]))
    monkeypatch.setattr(d.opening, "output_lock", lambda path: nullcontext())
    monkeypatch.setattr(d.opening, "write_json", lambda path, value: docs.__setitem__(str(path), deepcopy(value)))
    def collect(job):
        calls.append(job[3]["scene"])
        files.add(str(dest/job[3]["file"]))
        return {"scene": job[3]["scene"]}
    monkeypatch.setattr(d, "worker", collect)
    monkeypatch.setattr(d, "record", lambda path, entry, spec: dict(scene=entry["scene"], file=path.name))
    first = d.run(settings, runs, dest, workers=1)
    assert first["scenes"] == 2 and first["trials"] == 120 and calls == [1, 2]
    assert d.run(settings, runs, dest, workers=1) == first and calls == [1, 2]
    docs[str(dest/"plan.json")]["protocol"]["part"] = 1
    with pytest.raises(AssertionError):
        d.run(settings, runs, dest, workers=1)
