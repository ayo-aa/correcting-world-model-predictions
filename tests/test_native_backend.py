"""Backend orchestration fixtures use CPU arithmetic and explicitly synthetic audit reports."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

from nndl_research import native_backend as nb
from nndl_research.data import load_record
from nndl_research.experiment import SyntheticBackend, run_experiment, synthetic_plan


def fixture(tmp_path):
    plan = synthetic_plan()
    cfg = {}
    for key in ("sim_config", "checkpoint", "text_encoder", "vae_weights", "tracker_checkpoint"):
        path = tmp_path / key
        path.write_text(key)
        cfg[key] = str(path)
    cfg.update(scene_scheme="legacy", fixture_variant="standard", forecast_phase="pre", scene_revision="scene",
               tracker_iterations=6, tracker_support_grid=6, attempt_store=str(tmp_path / "attempts"), evidence={})
    plan["native_backend"] = cfg
    for group in [*plan["batches"], plan["validation"]]:
        for start in group:
            start["query_xy_px"] = [1,1]
    cfg["qualification_limits"] = {name: dict(metric="test_metric", op="le", threshold=1.)
                                   for names in nb.CHECKS.values() for name in names}
    binding = nb.qualification_binding(plan)
    for kind, names in nb.CHECKS.items():
        report = dict(kind=kind, binding_sha256=nb._digest(binding),
                      source_starts=[{k:s[k] for k in ("task","family_id")} for s in plan["batches"][0]],
                      checks={name:dict(passed=True, criterion="CPU fixture only",
                              measurements={"synthetic_count":1}) for name in names})
        for name in names:
            data_path = tmp_path / f"measurement-{name}.json"
            payload = dict(binding_sha256=report["binding_sha256"], check=name,
                           observations=[dict(s,test_metric=0.5) for s in report["source_starts"]])
            data_path.write_text(json.dumps(payload))
            report["checks"][name]["measurement_file"] = dict(path=str(data_path),sha256=nb.file_sha256(data_path))
        path = tmp_path / f"{kind}.json"
        path.write_text(json.dumps(report))
        cfg["evidence"][kind] = dict(path=str(path), sha256=nb.file_sha256(path))
    return plan, binding


@pytest.mark.parametrize("fault", ["weights", "phase", "unbound_report", "test_family", "failed_check", "absent"])
def test_native_readiness_rejects_invalid_evidence(tmp_path, fault):
    plan, binding = fixture(tmp_path)
    cfg = plan["native_backend"]
    assert len(nb._qualifications(plan, binding)) == 3
    if fault == "weights":
        Path(cfg["checkpoint"]).write_text("changed")
    elif fault == "phase":
        cfg["forecast_phase"] = "post"
    elif fault == "absent":
        del cfg["evidence"]["phase"]
    else:
        spec = cfg["evidence"]["tracker"]
        path = Path(spec["path"])
        report = json.loads(path.read_text())
        if fault == "unbound_report":
            report["binding_sha256"] = ""
        elif fault == "test_family":
            report["source_starts"][0]["family_id"] = "test-only"
        else:
            report["checks"]["translation"]["passed"] = False
        path.write_text(json.dumps(report))
        spec["sha256"] = nb.file_sha256(path)
    with pytest.raises(ValueError):
        nb._qualifications(plan, nb.qualification_binding(plan))


def test_native_orchestration_recovers_physical_attempt_once(tmp_path):
    plan, binding = fixture(tmp_path)
    evidence = nb._qualifications(plan, binding)
    synthetic = SyntheticBackend(plan)
    class Runtime:
        def __init__(self):
            self.count, self.interrupt = 0, True
            self.bridge = SimpleNamespace(revision=0)
        def capture(self, start, attempt, adapter, revision, identity, split, evidence):
            self.count += 1
            record = synthetic.collect(start, attempt, adapter, revision, identity, split)
            record.metadata["qualification_evidence"] = evidence
            return record
        def audit_scene(self, path):
            if self.interrupt:
                self.interrupt = False
                raise InterruptedError("synthetic interruption after durable raw save")
            return load_record(path)
        def audit_sampling(self, record, adapter):
            return record
    runtime = Runtime()
    class Backend(nb.NativeBackend):
        device = "cpu"
        synthetic = True
        def replay(self, record, adapter):
            return synthetic.replay(record, adapter)
    backend = Backend(plan, binding, evidence, runtime)
    with pytest.raises(InterruptedError):
        run_experiment(plan, tmp_path / "run", backend)
    assert runtime.count == 1
    assert len(list((tmp_path / "attempts").glob("*/raw"))) == 1
    result = run_experiment(plan, tmp_path / "run", backend)
    assert result["synthetic"] and runtime.count == 12
    assert len(list((tmp_path / "attempts").glob("*/qualified"))) == 12
    stale = next((tmp_path / "run/validation").glob("*/*/record/metadata.json"))
    content = json.loads(stale.read_text())
    content["success"] = True
    stale.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="audit receipt mismatch"):
        run_experiment(plan, tmp_path / "run", backend)


def test_failed_call_keeps_sampling_explicit(tmp_path, monkeypatch):
    from nndl_research.correction import ResidualCorrector
    from nndl_research.data import failed_generation_record, save_record
    plan, binding = fixture(tmp_path)
    start = plan["batches"][0][0]
    attempt = "1"*32
    synthetic = SyntheticBackend(plan)
    adapter = ResidualCorrector(4,3)
    src = synthetic.collect(start, attempt, adapter, 0, "weights", "train")
    raw = {k:v for k,v in src.arrays.items() if k.startswith(("history_", "scene_"))
           or k in ("world_to_pixel","query_xy_px")}
    rng = {k:np.arange(5, dtype=np.uint8) for k in ("sampling_video_rng","sampling_action_rng")}
    monkeypatch.setattr(nb, "_rng", lambda seed: rng)
    evidence = nb._qualifications(plan,binding)
    src.metadata.update(qualification_evidence=evidence,sampling_status="incomplete",
                        sampling_incomplete_reason="pending failed-call audit")
    fail = failed_generation_record(src.metadata, dict(raw,**rng), reason="policy timeout")
    path = Path(plan["native_backend"]["attempt_store"]) / attempt / "raw"
    save_record(path,fail)
    runtime = SimpleNamespace(audit_scene=load_record, bridge=SimpleNamespace(revision=0))
    backend = nb.NativeBackend(plan,binding,evidence,runtime)
    checked = backend.recover(attempt,start,adapter,0,"weights","train")
    assert checked.metadata["sampling_status"] == "failed_inputs_verified"
    assert not checked.metadata["success"] and len(checked.arrays["executed_row"]) == 0
    assert load_record(path.parent / "qualified", require_replay=True)

def test_numeric_evidence_must_satisfy_predeclared_limit(tmp_path):
    plan, binding = fixture(tmp_path)
    spec = plan["native_backend"]["evidence"]["phase"]
    path = Path(spec["path"])
    report = json.loads(path.read_text())
    artifact = report["checks"]["native_tick_alignment"]["measurement_file"]
    measurements = Path(artifact["path"])
    values = json.loads(measurements.read_text())
    values["observations"][0]["test_metric"] = 1000
    measurements.write_text(json.dumps(values))
    artifact["sha256"] = nb.file_sha256(measurements)
    path.write_text(json.dumps(report))
    spec["sha256"] = nb.file_sha256(path)
    with pytest.raises(ValueError, match="fails its declared threshold"):
        nb._qualifications(plan, binding)
