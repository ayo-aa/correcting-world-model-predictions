"""Check CPU audit handling of unqualified and incomplete allocations."""
import pytest
import audit_critic_rollouts as audit


def test_no_trigger_stays_in_audit_denominator(monkeypatch, tmp_path):
    parent = dict(scene=10, task="lift_cube", role="fit")
    allocation = dict(file="example.npz")
    row = dict(scene=10, task="lift_cube", role="fit", source="example.npz", tick=None, paths=[])
    monkeypatch.setattr(audit, "setup", lambda *args: (parent, {}, None))
    assert audit.verify_scene(({}, tmp_path, tmp_path, row, allocation, tmp_path, "protocol")) == row


def test_no_trigger_with_unexpected_outcomes_is_rejected(monkeypatch, tmp_path):
    parent = dict(scene=10, task="lift_cube", role="fit")
    row = dict(scene=10, task="lift_cube", role="fit", source="example.npz", tick=None, paths=[{}])
    monkeypatch.setattr(audit, "setup", lambda *args: (parent, {}, None))
    with pytest.raises(AssertionError):
        audit.verify_scene(({}, tmp_path, tmp_path, row, dict(file="example.npz"), tmp_path, "protocol"))
