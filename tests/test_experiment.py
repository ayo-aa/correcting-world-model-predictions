from copy import deepcopy
import json
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest
import torch

from nndl_research.experiment import SyntheticBackend, check_plan, run_experiment, synthetic_plan


class CountedBackend(SyntheticBackend):
    def __init__(self, plan):
        super().__init__(plan)
        self.calls = []
    def collect(self, start, attempt_id, adapter, revision, identity, split):
        self.calls.append((start["start_id"], attempt_id, revision, split))
        return super().collect(start, attempt_id, adapter, revision, identity, split)


def read(path):
    return json.loads(path.read_text())


def test_resume_source_allocations_and_empty_update(tmp_path):
    plan = synthetic_plan()
    backend = CountedBackend(plan)
    selection = run_experiment(plan, tmp_path, backend)
    assert selection["synthetic"]
    assert selection == run_experiment(plan, tmp_path, backend)
    train = [attempt for _, attempt, _, split in backend.calls if split == "train"]
    val = [r for r in backend.calls if r[3] == "validation"]
    assert len(train) == plan["train_attempts"] and len(val) == 6
    assert len({r[1] for r in backend.calls}) == len(backend.calls)
    assert len({r[0] for r in val}) == plan["validation_starts"]
    with sqlite3.connect(tmp_path / "publications/000003/consumed.sqlite") as db:
        assert {i[0] for i in db.execute("SELECT attempt_id FROM consumed")} == set(train)
    states = [read(tmp_path / f"publications/{i:06d}/state.json") for i in range(4)]
    assert [s["revision"] for s in states] == [0, 1, 1, 2]
    assert states[2]["executions"] == 2 and not states[2]["updated"]
    assert states[2]["identity"] == states[1]["identity"]
    opt = torch.load(tmp_path / "publications/000003/optimizer.pt", weights_only=True)
    assert all(int(p["step"]) == 2 for p in opt["state"].values())


@pytest.mark.parametrize("phase", ["before_publish", "after_publish"])
def test_checkpoint_publication_recovery(tmp_path, phase):
    plan = synthetic_plan()
    backend = CountedBackend(plan)
    def stop(current, name):
        if current == phase and name == "000001":
            raise InterruptedError("injected process interruption")
    with pytest.raises(InterruptedError):
        run_experiment(plan, tmp_path / "interrupted", backend, hook=stop)
    published = tmp_path / "interrupted/publications/000001"
    assert published.exists() == (phase == "after_publish")
    recovered = run_experiment(plan, tmp_path / "interrupted", backend)
    clean = run_experiment(plan, tmp_path / "clean", CountedBackend(plan))
    assert recovered["adapter_identity"] == clean["adapter_identity"]
    assert recovered["source_validation_loss"] == clean["source_validation_loss"]
    assert len(backend.calls) == 12
    assert not list(published.parent.glob(".transaction-*"))


def test_source_leakage_and_balance():
    plan = synthetic_plan()
    bad = deepcopy(plan)
    bad["validation"][0]["task"] = "drawer"
    with pytest.raises(ValueError, match="Held-out"):
        check_plan(bad)
    bad = deepcopy(plan)
    bad["batches"][0].append(dict(bad["batches"][0][0], start_id="extra"))
    with pytest.raises(ValueError, match="balance"):
        check_plan(bad)
    bad = deepcopy(plan)
    bad["validation"][0]["scene_seed"] = bad["batches"][0][0]["scene_seed"]
    with pytest.raises(ValueError, match="multiple family"):
        check_plan(bad)
    bad = deepcopy(plan)
    bad["validation"][0]["family_id"] = bad["batches"][0][0]["family_id"]
    with pytest.raises(ValueError, match="split"):
        check_plan(bad)


def test_unresolved_collection_and_stale_records(tmp_path):
    plan = synthetic_plan()
    class Fault(CountedBackend):
        def collect(self, *args):
            raise InterruptedError("collector unavailable")
        def recover(self, *args):
            return None
    with pytest.raises(InterruptedError):
        run_experiment(plan, tmp_path, Fault(plan))
    with pytest.raises(RuntimeError, match="Unresolved collection"):
        run_experiment(plan, tmp_path, Fault(plan))
    class Stale(CountedBackend):
        def collect(self, *args):
            record = super().collect(*args)
            record.metadata["adapter_revision"] = "stale"
            return record
    with pytest.raises(ValueError, match="stale"):
        run_experiment(plan, tmp_path / "stale", Stale(plan))
    assert not (tmp_path / "stale/publications/000001").exists()


def test_native_cli_fails_closed(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts/run_transfer_experiment.py"
    output = subprocess.run([sys.executable, str(script), "--run-dir", str(tmp_path)], capture_output=True, text=True)
    assert output.returncode and "qualified frozen tracker" in output.stderr
    assert not list(tmp_path.iterdir())


def test_resume_requires_unchanged_plan(tmp_path):
    plan = synthetic_plan()
    run_experiment(plan, tmp_path, CountedBackend(plan))
    plan["optimizer"]["lr"] = 0.11
    with pytest.raises(ValueError, match="identical plan"):
        run_experiment(plan, tmp_path, CountedBackend(plan))


def test_cached_validation_requires_matching_record(tmp_path):
    plan = synthetic_plan()
    run_experiment(plan, tmp_path, CountedBackend(plan))
    metadata = tmp_path / "validation/000000/0/record/metadata.json"
    record = read(metadata)
    record["termination_reason"] = "changed after scoring"
    metadata.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="changed after scoring"):
        run_experiment(plan, tmp_path, CountedBackend(plan))
