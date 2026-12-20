"""Collect the frozen opening probes on 54 blinded development layouts.

The original collector and source manifests remain unchanged. Each worker
temporarily admits the test role while preserving every original replay check.
Only the archived contact-scenes-v1 and contact-test-v1 inputs are supported.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
from unittest.mock import patch

import opening_probe as opening


def jobs(runs, part=0, total=1):
    """Validate the complete fixed assignment before opening any outcome arrays."""
    if total < 1 or not 0 <= part < total:
        raise ValueError("Choose a valid deterministic shard")
    source, panel = runs/"contact-scenes-v1", runs/"contact-test-v1"
    src = json.loads((source/"complete.json").read_text())
    data = json.loads((panel/"complete.json").read_text())
    assert src["settings"] == data["settings"] == opening.SETTINGS_SHA
    assert data["paths"] == opening.sha(source/"complete.json")
    assert data["roles"] == ["test"] and data["training"] is False
    assert data["program"] == opening.sha(Path(__file__).with_name("contact_panel.py"))
    assert data["collector"] == opening.sha(Path(__file__).with_name("contact_branches.py"))
    for name, digest in src["code"].items():
        assert Path(name).name == name and opening.sha(Path(__file__).with_name(name)) == digest
    rows = [r for r in src["rows"] if r["role"] == "test"]
    wanted = {(r, t, s) for r, t, s in opening.plan() if r == "test"}
    assert len(wanted) == len(rows) == len({r["scene"] for r in rows}) == 54
    assert {(r["role"], r["task"], r["scene"]) for r in rows} == wanted
    rows.sort(key=lambda r: (r["task"], r["scene"]))
    by_file = {r["file"]: r for r in data["rows"]}
    assert len(by_file) == len(data["rows"]) == 54
    assert set(by_file) == {r["file"] for r in rows}
    assigned = []
    for row in rows[part::total]:
        assert row["file"] == opening.filename("test", row["task"], row["scene"])
        assert opening.sha(source/row["file"]) == row["sha"]
        assert opening.sha(panel/row["file"]) == by_file[row["file"]]["sha"]
        assigned.append(dict(row, panel=panel.name, panel_sha=by_file[row["file"]]["sha"]))
    version = opening.versions()
    version["drive_unseen.py"] = opening.sha(Path(__file__))
    version["contact_branches.py"] = opening.sha(Path(__file__).with_name("contact_branches.py"))
    protocol = dict(format="common-opening-probe-development-v1", source=opening.sha(source/"complete.json"),
        panels={panel.name: opening.sha(panel/"complete.json")}, settings=opening.SETTINGS_SHA,
        roles=["test"], part=part, total=total, assigned_count=54,
        tick=opening.TICK, horizon=opening.H, labels=list(opening.LABELS), delays=list(opening.DELAYS),
        regimes=[list(r) for r in opening.REGIMES], friction_multiplier=1., version=version,
        axes=["delay", "rates", "probe", "post_action_tick"],
        hand_fields=["wrist_x", "wrist_y", "wrist_z", "measured_closure", "pinch_x", "pinch_y", "pinch_z",
                     "qw", "qx", "qy", "qz"], position_unit="metres",
        priming="clipped last actual prefix command", sample="54 blinded original development layouts")
    return assigned, protocol


def record(path, entry, protocol):
    assert entry["role"] == "test" and protocol["roles"] == ["test"]
    return opening.record(path, entry, protocol)


def worker(job):
    """The temporary role admission is local to this sequential worker process."""
    entry, protocol = job[3:5]
    assert entry["role"] == "test" and entry["panel"] == "contact-test-v1"
    assert protocol["roles"] == ["test"]
    # ProcessPoolExecutor starts this wrapper in each child, including spawn.
    # Every original nominal replay, state, inertia and command check executes.
    with patch.object(opening, "ROLES", ("test",)):
        return opening.worker(job)


def run(settings, runs, dest, workers=4, part=0, total=1):
    if not __debug__:
        raise RuntimeError("Replay checks require Python assertions")
    assert not os.environ.get("SLURM_JOB_GPUS") and opening.sha(settings) == opening.SETTINGS_SHA
    assert 0 < workers <= int(os.environ.get("SLURM_CPUS_PER_TASK", workers))
    entries, protocol = jobs(runs, part, total)
    cfg = json.loads(settings.read_text())["config"]
    with opening.output_lock(dest):
        planned = dict(protocol=protocol, assigned=entries)
        if (dest/"plan.json").exists():
            assert json.loads((dest/"plan.json").read_text()) == planned
        else:
            opening.write_json(dest/"plan.json", planned)
        pending = [(cfg, runs, dest, e, protocol) for e in entries if not (dest/e["file"]).exists()]
        for entry in entries:
            if (dest/entry["file"]).exists():
                record(dest/entry["file"], entry, protocol)
        if workers == 1:
            for job in pending:
                worker(job)
        elif pending:
            with ProcessPoolExecutor(max_workers=min(workers, len(pending))) as pool:
                for row in pool.map(worker, pending):
                    print("Completed", row["scene"], row["task"], flush=True)
        rows = [record(dest/e["file"], e, protocol) for e in entries]
        result = dict(protocol=protocol, rows=rows, verified=True, scenes=len(rows),
                      trials=len(rows)*len(opening.DELAYS)*len(opening.REGIMES)*len(opening.LABELS),
                      job=os.environ.get("SLURM_JOB_ID"))
        if (dest/"complete.json").exists():
            old = json.loads((dest/"complete.json").read_text())
            assert {k: v for k, v in old.items() if k != "job"} == {k: v for k, v in result.items() if k != "job"}
        else:
            opening.write_json(dest/"complete.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("settings", "runs", "dest"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--total", type=int, default=1)
    run(**vars(parser.parse_args()))
