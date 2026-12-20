"""Verify paired changes, time limits and the audited development split."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

import grip_ceiling as g


def test_oracle_identity_for_every_binary_grip_table():
    bits = np.arange(4096)[:, None] >> np.arange(12)
    y = (bits & 1).astype(bool).reshape(-1, 2, 6)
    summary = g._ceiling(y, len(y))
    joint = y.sum(1).max(1)
    aware = y.max(2).sum(1)
    assert summary["joint_oracle"]["both"]["successes"] == joint.sum()
    assert summary["condition_oracle"]["both"]["successes"] == aware.sum()
    assert summary["disjoint_optimal"] == (aware > joint).sum()
    assert summary["condition_minus_joint"]["change"] == (aware - joint).mean() / 2
    assert sum(summary[k] for k in ("neither", "one_surface", "shared_optimal",
                                    "disjoint_optimal")) == len(y)
    assert summary["native_rescuable_starts"] == (aware > y[:, :, 0].sum(1)).sum()
    for i, name in enumerate(g.LABELS):
        fixed = summary["fixed"][name]["both"]
        delta = y[:, :, i].astype(int) - y[:, :, 0].astype(int)
        assert fixed["rescues"] == (delta == 1).sum()
        assert fixed["harms"] == (delta == -1).sum()
        assert fixed["change"] == delta.mean()


def example():
    tape = np.full(g.SHAPE, -1)
    tape[:, 0] = 15
    delay = np.full(g.SHAPE, -1)
    delay[0, 0], delay[1, 1], delay[1, 2] = 15, 35, 70
    status = np.zeros(g.SHAPE, dtype=int)
    status[0, 0], status[1, 2] = 1, -1
    return g.Case("a", 1, 21, 100, 36, tape, delay, status)


def test_rescues_and_harms_use_paired_surfaces_and_preserve_missing_triggers():
    row = example()
    report = g._group([row, g.Case("a", 2, None, 100)])
    assert (report["assigned"], report["eligible"], report["skipped"]) == (2, 1, 1)
    replan = report["replan"]
    assert replan["disjoint_optimal"] == replan["native_rescuable_starts"] == 1
    assert replan["native_joint_improvable_starts"] == 0
    assert replan["condition_minus_joint"]["change"] == .5
    assert replan["condition_minus_joint"]["change_all"] == .25
    alt = replan["fixed"]["closure"]
    assert alt["both"]["change"] == 0
    assert alt["low"]["harms"] == alt["high"]["rescues"] == 1
    assert report["replan_minus_tape"]["fixed"]["original"]["both"]["change"] == -.5
    assert report["replan_minus_tape"]["changed_outcomes"] == 3
    assert report["matched_minus_tape"]["changed_outcomes"] == 2
    assert report["replan_minus_tape"]["changed_first_choices"] == 1
    assert report["replan_after_recording"] == 1
    detail = g._detail(row)
    assert detail["changed_labels"] == [[], ["original", "closure", "earlier"]]
    assert detail["replan"]["joint_grips"] == ["original", "closure", "earlier"]
    assert detail["replan"]["condition_value"] == 1.
    assert detail["replan"]["joint_value"] == .5
    json.dumps([detail, report], allow_nan=False)


def test_retention_excludes_late_finishes_from_measured_losses():
    report = g._group([example()])
    assert report["retention"]["all_branches"]["both"] == dict(
        successes=3, retained=1, negative_check=1, late=1)
    assert report["confirmed_15"]["condition_oracle"]["both"]["successes"] == 1
    assert report["possible_15"]["condition_oracle"]["both"]["successes"] == 2


def test_all_skipped_layouts_have_zero_assigned_gain_and_undefined_conditional_rate():
    report = g._group([g.Case("a", 1, None, 100)])
    result = report["replan"]["condition_minus_joint"]
    assert result["change_all"] == 0.
    assert result["change"] is None and result["rate"] is None
    json.dumps(report, allow_nan=False)


def branch_arguments(folder):
    paths = []
    for level, action in g.CELLS:
        paths.append(dict(level=level, action=action, hit=None, retained=None, steps=100,
                          contact_checks=0, file=f"1-{level}-{action}.npz", sha="0" * 64))
    row = dict(task="a", scene=1, tick=21, paths=paths)
    parent = dict(task="a", scene=1, deadline=100)
    replay = dict(task="a", scene=1, first=21,
                  rows=[dict(tick=21, remaining=50, hits=np.full(g.SHAPE, -1).tolist())])
    counts = dict(local_branches_checked=0, audited_branches=0, replan_steps=0, contact_checks=0)
    return folder, "protocol", row, parent, {"original": np.zeros((71, 13))}, 21, replay, counts


def test_check_first_window_late_completions_and_malformed_branches():
    with TemporaryDirectory() as folder:
        args = branch_arguments(Path(folder))
        row = args[2]
        row["paths"][0].update(hit=85, retained=False)
        row["paths"][1].update(hit=86, retained=None)
        case = g._case(*args)
        assert case.retained[0, :2].tolist() == [0, -1]
        assert args[-1]["audited_branches"] == 12
        row["paths"][1]["retained"] = False
        with pytest.raises(ValueError, match="retention"):
            g._case(*args)
        row["paths"][1]["retained"] = None
        args[-2]["rows"][0]["hits"][0][0] = 12
        with pytest.raises(ValueError, match="First 12"):
            g._case(*args)
        row["paths"].pop()
        with pytest.raises(ValueError, match="12 distinct"):
            g._case(*args)
        row["tick"] = 33
        with pytest.raises(ValueError, match="trigger"):
            g._case(*args)


def make_parts(root):
    order = [(t, n) for r, t, n in g.plan() if r == "test"]
    for i in range(2):
        case, proof = root / f"part-{i}", root / f"proof-{i}"
        case.mkdir()
        proof.mkdir()
        rows = [dict(task=t, scene=n, tick=None, paths=[]) for t, n in order[i::2]]
        protocol = dict(part=i, panel="a", version=g.versions())
        file = case / "complete.json"
        file.write_text(json.dumps(dict(protocol=json.dumps(protocol), rows=rows)))
        audit = dict(source=g.sha(file), program=g.sha(g.SOURCE / "audit_contact_replan.py"),
                     protocol=protocol, rows=rows)
        (proof / "complete.json").write_text(json.dumps(audit))


def test_manifest_coverage_requires_both_matching_audits_and_54_distinct_scenes():
    with TemporaryDirectory() as d:
        root = Path(d)
        args = root, "a", "part-*", "proof-*"
        with pytest.raises(FileNotFoundError):
            g._audited_parts(*args)
        make_parts(root)
        parts, _ = g._audited_parts(*args)
        assert sum(len(v["rows"]) for _, v in parts.values()) == 54
        proof, src = root / "proof-0/complete.json", root / "part-0/complete.json"
        audit, raw = g._read(proof), g._read(src)
        audit["rows"][0]["tick"] = 21
        proof.write_text(json.dumps(audit))
        with pytest.raises(ValueError, match="Audited outcomes"):
            g._audited_parts(*args)
        raw["rows"][0] = deepcopy(raw["rows"][1])
        src.write_text(json.dumps(raw))
        audit.update(source=g.sha(src), rows=raw["rows"])
        proof.write_text(json.dumps(audit))
        with pytest.raises(ValueError, match="misplaced development"):
            g._audited_parts(*args)
