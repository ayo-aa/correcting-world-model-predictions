"""Leakage, identity and nullable retention checks for critic data."""
import json
from pathlib import Path

import numpy as np
import pytest

import critic_data as c


def write_json(path, obj):
    path.write_text(json.dumps(obj))


def panel(tmp_path):
    folder = tmp_path/"panel"
    folder.mkdir()
    rows = []
    for scene, role, eligible in ((1, "fit", True), (2, "select", False)):
        file = folder/f"{role}-{scene}-lift_cube.npz"
        h = np.zeros((3, 7, 11), np.float32)
        obj = np.zeros((3, 7, scene, 3), np.float32)
        u = np.zeros((3, 6, 12, 13), np.float32)
        u[1, :, :, 12] = .5
        # Data after the first qualifying state must never select the trigger.
        h[2] = np.nan
        obj[2] = np.nan
        u[2] = np.nan
        np.savez(file, role=role, scene=scene, task="lift_cube", source=f"source-{scene}",
                 settings=c.LEVELS, menu=c.LABELS, tick=[21, 33, 45],
                 already=[not eligible, False, False], prior_hand=h, prior_obj=obj,
                 requested=u, past=np.zeros((3, 6, 13), np.float32), size=np.ones((scene, 3), np.float32)*.02,
                 obj=np.array([{"forbidden_future": True}], dtype=object),
                 hand=np.array([{"forbidden_future": True}], dtype=object),
                 flags=np.array([{"forbidden_future": True}], dtype=object))
        rows.append(dict(file=file.name, sha=c.sha(file), ticks=3))
    write_json(folder/"complete.json", dict(rows=rows, roles=["fit", "select"], settings=c.SETTINGS_SHA,
        program=c.sha(Path(c.__file__).with_name("contact_panel.py")), paths="source-manifest"))
    return folder


def audited(tmp_path, records, n=2):
    """Construct audit-consistent deterministic outcomes with one late success."""
    runs = tmp_path/"runs"
    runs.mkdir()
    assigned = [dict(scene=r["scene"], task=r["task"], role=r["role"], file=r["source"],
                     sha=r["source_sha"], panel_sha=r["panel_sha"]) for r in records]
    for part in range(n):
        case = runs/f"critic-fit-{part}-v1"
        audit = runs/f"critic-fit-{part}-audit-v1"
        case.mkdir()
        audit.mkdir()
        protocol = dict(format="critic-native-continuation-v1", source=records[0]["source_manifest_sha"],
            panel=records[0]["panel_manifest_sha"], settings=c.SETTINGS_SHA, roles=["fit", "select"],
            shard=part, shards=n, limit=None, total_assigned=len(records), version=c.versions(),
            cells=[[level, action] for level in (1, 2) for action in range(6)])
        serialized = json.dumps(protocol, sort_keys=True)
        rows = []
        for record in records[part::n]:
            row = {k: record[k] for k in ("scene", "task", "role", "source", "tick")}
            row["paths"] = []
            if record["index"] is not None:
                for level in (1, 2):
                    for action in range(6):
                        success = bool((level+action) % 2)
                        hit = (58 if action == 5 else 40) if success else None
                        deadline = 60
                        steps = min(deadline, hit+15 if hit is not None else deadline)
                        available = hit is not None and hit+15 <= steps
                        cond = np.ones(steps+1, dtype=bool)
                        if action == 2:
                            cond[45] = False
                        retained = bool(cond[hit+15]) if available else None
                        continuous = bool(cond[hit:hit+16].all()) if available else None
                        meta = dict(protocol=serialized, scene=record["scene"], task=record["task"],
                            role=record["role"], source=record["source"], shift=record["tick"],
                            level=level, action=action, world=level+2, settings=[0, c.LEVELS[level]],
                            summary=dict(success=success, success_tick=hit), deadline=deadline,
                            retained=retained, contact_checks=7)
                        file = case/f"{record['scene']}-{level}-{action}.npz"
                        np.savez(file, metadata=json.dumps(meta), physical=np.zeros((steps, 13)), conditions=cond)
                        row["paths"].append(dict(level=level, action=action, hit=hit, retained=retained,
                            steps=steps, contact_checks=7, success=success, continuous_retention=continuous,
                            late_success=bool(hit is not None and not available), file=file.name, sha=c.sha(file)))
            rows.append(row)
        write_json(case/"plan.json", dict(protocol=protocol, assigned=assigned[part::n]))
        write_json(case/"complete.json", dict(protocol=serialized, rows=rows))
        write_json(audit/"complete.json", dict(protocol=protocol, rows=rows, source=c.sha(case/"complete.json"),
            program=c.sha(Path(c.__file__).with_name("audit_critic_rollouts.py")),
            replay_program=c.sha(Path(c.__file__).with_name("audit_contact_replan.py"))))
    return runs


def test_windows_read_only_available_fields_and_keep_ineligible(tmp_path):
    records, x = c.windows(panel(tmp_path), ["fit", "select"])
    assert [(r["scene"], r["tick"], r["index"]) for r in records] == [(1, 33, 0), (2, None, None)]
    assert set(x) == set(c.INPUTS)
    assert x["requested"].shape == (1, 6, 12, 13)
    assert x["prior_obj"].shape == (1, 7, 5, 3)
    assert x["mask"].tolist() == [[True, False, False, False, False]]
    assert not x["size"][:, 1:].any()


def test_no_trigger_has_correct_empty_shapes(tmp_path):
    records, x = c.windows(panel(tmp_path), ["select"])
    assert records[0]["index"] is None
    assert x["requested"].shape == (0, 6, 12, 13)


def test_audited_labels_have_action_then_condition_order_and_missing_checks(tmp_path):
    records, _ = c.windows(panel(tmp_path), ["fit", "select"])
    data = c.labels(audited(tmp_path, records), "fit", records, n=2)
    assert all(v.shape == (1, 6, 2) for v in data.values())
    assert data["success"][0, 0].tolist() == [True, False]
    assert data["retained"][0, 0, 0] == 1 and np.isnan(data["retained"][0, 0, 1])
    assert data["continuous_retention"][0, 2, 0] == 0
    assert data["late_success"][0, 5, 1]
    assert not data["retention_available"][0, 5, 1]
    assert np.isnan(data["retained"][0, 5, 1])


def test_test_role_is_rejected_before_file_access(tmp_path):
    with pytest.raises(ValueError, match="roles"):
        c.labels(tmp_path/"nonexistent", "fresh", [dict(role="test")])


def test_missing_audit_fails_closed(tmp_path):
    records, _ = c.windows(panel(tmp_path), ["fit", "select"])
    runs = audited(tmp_path, records)
    (runs/"critic-fit-0-audit-v1/complete.json").unlink()
    with pytest.raises(FileNotFoundError):
        c.labels(runs, "fit", records, n=2)


def test_changed_rollout_bytes_are_rejected(tmp_path):
    records, _ = c.windows(panel(tmp_path), ["fit", "select"])
    runs = audited(tmp_path, records)
    (runs/"critic-fit-0-v1/1-1-0.npz").write_bytes(b"changed")
    with pytest.raises(AssertionError):
        c.labels(runs, "fit", records, n=2)


def test_scene_identity_mismatch_is_rejected(tmp_path):
    records, _ = c.windows(panel(tmp_path), ["fit", "select"])
    runs = audited(tmp_path, records)
    records[0]["task"] = "different"
    with pytest.raises(AssertionError):
        c.labels(runs, "fit", records, n=2)


def test_audit_result_identity_is_required(tmp_path):
    records, _ = c.windows(panel(tmp_path), ["fit", "select"])
    runs = audited(tmp_path, records)
    file = runs/"critic-fit-0-audit-v1/complete.json"
    data = json.loads(file.read_text())
    data["rows"][0]["paths"][0]["success"] = False
    write_json(file, data)
    with pytest.raises(AssertionError):
        c.labels(runs, "fit", records, n=2)


def test_labels_allow_a_training_only_view_without_returning_validation(tmp_path):
    records, _ = c.windows(panel(tmp_path), ["fit", "select"])
    runs = audited(tmp_path, records)
    out = c.labels(runs, "fit", records[:1], n=2)
    assert out["success"].shape == (1, 6, 2)


def test_input_provenance_mismatch_is_rejected(tmp_path):
    records, _ = c.windows(panel(tmp_path), ["fit", "select"])
    runs = audited(tmp_path, records)
    records[0]["panel_manifest_sha"] = "different-panel"
    with pytest.raises(AssertionError):
        c.labels(runs, "fit", records, n=2)
