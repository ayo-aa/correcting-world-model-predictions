"""Synthetic-only checks; no native labels or external fixture files are opened."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

import timing_live_results as r
from paired_layouts import Paired


def policies():
    identity = np.broadcast_to(np.eye(5), (2, 5, 5)).copy()
    return {f"{noise}_{kind}_{option}": identity.copy()
            for noise in ("exact", "noise")
            for kind in ("direct", "sparse", "recurrent", "readout", "cleared")
            for option in ("first", "pregrasp", "learned", "informative", "uniform")}


def test_paired_matched_reversed_and_uninformative_effects():
    sources = np.array([43000, 43100])
    tasks = np.array(["a", "a", "b", "b"])
    delays = [2, 4]
    y = np.zeros((4, 2, 5))
    y[:, 0, 2], y[:, 1, 4] = 1, 1
    p = policies()["exact_direct_first"]
    table = Paired(sources//100, tasks, repetitions=100)
    matched = r.probabilities(p, delays)
    assert r.score(y, matched).mean() == 1.
    assert r.score(y, r.probabilities(p, delays, "reversed")).mean() == .5
    assert r.score(y, r.probabilities(p, delays, "swap_2_4")).mean() == 0.
    np.testing.assert_allclose(r.score(y, r.probabilities(p, delays, "no_information")), .4)
    out = r.contrasts(y, matched, r.probabilities(p, delays, "no_information"), table, sources)
    assert out["mean"] == pytest.approx(.6)
    np.testing.assert_allclose(out["interval"], [.6, .6])
    assert set(out["by_source"]) == {"43000", "43100"}


def test_subgroup_analysis_preserves_same_no_information_policy():
    p = policies()["exact_direct_first"]
    overall = r.probabilities(p, [0, 2, 2, 4, 4], "no_information")
    single = r.probabilities(p, [2], "no_information")
    np.testing.assert_array_equal(single[:, 0], overall[:, 1])
    np.testing.assert_allclose(single[0, 0], [.2, 0., .4, 0., .4])


def test_uniform_actions_are_scored_before_marginalizing():
    y = np.array([[[0., 1., 0., 1., 0.]]])
    p = np.full((1, 1, 5), .2)
    assert r.score(y, p)[0, 0, 0] == .4
    # Comparing random policies requires explicit joint-outcome bounds.
    table = Paired([430], ["a"], repetitions=100)
    result = r.contrasts(y, p, p, table, np.array([43000]))
    assert result["mean"] == 0.
    assert result["win_rate_bounds"] == [0., .4]
    assert result["action_disagreement_bounds"] == [0., 1.]


def test_fixed_comparator_has_identified_wins_and_losses():
    y = np.array([[[0., 1., 0., 0., 0.]], [[1., 0., 0., 0., 0.]]])
    p = np.broadcast_to(np.eye(5)[1], (2, 1, 5))
    q = np.broadcast_to(np.eye(5)[0], (2, 1, 5))
    table = Paired([430, 431], ["a", "a"], repetitions=100)
    out = r.contrasts(y, p, q, table, np.array([43000, 43100]))
    assert out["mean"] == 0.
    assert out["win_rate_bounds"] == out["loss_rate_bounds"] == [.5, .5]


def test_full_summary_keeps_simple_measurement_and_retention_bounds():
    y = np.zeros((2, 2, 5))
    y[:, 0, 2], y[:, 1, 4] = 1, 1
    extra = {k: np.zeros_like(y) for k in ("retained_lower", "retained_upper", "continuous_lower",
             "continuous_upper", "late_success", "target_estimate_correct")}
    extra["retained_upper"] = y.copy()
    extra["continuous_upper"] = y.copy()
    result = r.summarize(y, extra, [2, 4], policies(), np.array([43000, 43100]),
                         np.array(["a", "b"]), repetitions=100)
    method = result["methods"]["exact_recurrent_first"]
    assert method["success_rate"] == 1.
    assert method["paired"]["measured_prior_first"]["mean"] == 0.
    assert method["paired"]["target_only_after_12"]["mean"] == 1.
    assert method["retained_gain_bounds_vs_target_only"] == [0., 1.]
    assert result["bounds"]["common_action"] == .5
    assert result["bounds"]["informed"] == 1.


@pytest.fixture(params=[1, 4, 9, 60])
def virtual_bank(monkeypatch, request):
    """Build virtual manifests for all 54 layouts and 1,350 audited branches."""
    shards = request.param
    runs = Path("/virtual/runs")
    docs, bundles = {}, {}
    digest = lambda path: "digest:"+str(path)
    entries = [dict(task=task, scene=scene, role=role, file=f"{role}-{scene}-{task}.npz")
               for role, task, scene in r.scene_plan() if role == "test"]
    entries.sort(key=lambda e: (e["role"], e["task"], e["scene"], e["file"]))
    protocols = []
    for part in range(shards):
        spec = dict(format="timing-live-first-window-v1", roles=["test"], part=part, total=shards,
                    conditions=list(r.CONDITIONS), offsets=list(range(5)), scenes=None, tasks=None, limit=None,
                    cells=[[name, *r.live.CONDITIONS[name], c] for name in r.CONDITIONS for c in range(5)])
        protocols.append(spec)
        raw_protocol = json.dumps(spec, sort_keys=True)
        rows = []
        case = runs/f"timing-live-{part}-v1"
        for entry in entries[part::shards]:
            row = dict(task=entry["task"], scene=entry["scene"], role="test", source=entry["file"], tick=21, paths=[])
            for name, delay, mu, c in spec["cells"]:
                success = c == delay
                late = success and c == 4
                result = dict(delay=delay, mu=mu, offset=c, estimate=delay, success=success,
                              hit=50 if success else None, retained=True if success and not late else None,
                              continuous_retention=True if success and not late else None,
                              late_success=late, steps=60, contact_checks=1)
                file = r.live.filename(entry["scene"], name, c)
                bundles[str(case/file)] = dict(metadata=json.dumps(dict(
                    protocol=raw_protocol, source=entry["file"], fixture_result=result)))
                row["paths"].append(dict(result, condition=name, file=file, sha=digest(case/file)))
            rows.append(row)
        docs[str(case/"plan.json")] = dict(protocol=spec, assigned=entries[part::shards])
        docs[str(case/"complete.json")] = dict(protocol=raw_protocol, rows=rows)
        docs[str(runs/f"timing-live-{part}-audit-v1"/"complete.json")] = dict(protocol=spec,
            rows=deepcopy(rows), source=digest(case/"complete.json"),
            program=digest(Path(r.__file__).with_name("audit_timing_live.py")))
    monkeypatch.setattr(r, "read", lambda path: deepcopy(docs[str(path)]))
    monkeypatch.setattr(r.live, "sha", digest)
    monkeypatch.setattr(r.live, "allocation", lambda source, panel, roles, conditions, offsets, part, total,
                        scenes, tasks, limit: (deepcopy(entries[part::shards]), deepcopy(protocols[part])))
    monkeypatch.setattr(r.live, "setup", lambda source, panel, entry: (
        dict(task=entry["task"], scene=entry["scene"], role="test"), {}, 21))
    monkeypatch.setattr(r.live, "check", lambda meta, *args: meta["fixture_result"])
    class Bundle(dict):
        def __enter__(self): return self
        def __exit__(self, *args): return None
        @property
        def files(self): return list(self)
    monkeypatch.setattr(r.np, "load", lambda path, **kwargs: Bundle(deepcopy(bundles[str(path)])))
    return runs, docs, bundles, shards


def test_all_audited_labels_have_condition_and_offset_order(virtual_bank):
    runs, _, _, shards = virtual_bank
    rows, data, hashes = r.load(runs, shards)
    assert len(rows) == 54 and len(hashes) == 2*shards
    assert data["success"].shape == (54, 5, 5) and data["qualified"].all()
    for j, name in enumerate(r.CONDITIONS):
        delay = r.live.CONDITIONS[name][0]
        assert data["success"][:, j, delay].all()
        if delay == 4:
            assert not data["retained_lower"][:, j, delay].any()
            assert data["retained_upper"][:, j, delay].all()


def test_missing_audit_prevents_label_exposure(virtual_bank):
    runs, docs, _, shards = virtual_bank
    del docs[str(runs/"timing-live-0-audit-v1/complete.json")]
    with pytest.raises(KeyError):
        r.load(runs, shards)


def test_audit_raw_disagreement_fails_closed(virtual_bank):
    runs, docs, _, shards = virtual_bank
    docs[str(runs/"timing-live-0-audit-v1/complete.json")]["rows"][0]["paths"][0]["success"] = False
    with pytest.raises(AssertionError):
        r.load(runs, shards)


def test_branch_digest_and_identity_are_required(virtual_bank):
    runs, docs, _, shards = virtual_bank
    for directory in ("timing-live-0-v1", "timing-live-0-audit-v1"):
        docs[str(runs/directory/"complete.json")]["rows"][0]["paths"][0]["sha"] = "wrong"
    with pytest.raises(AssertionError):
        r.load(runs, shards)


def test_optional_conditions_cannot_silently_change_primary_sample(virtual_bank):
    runs, docs, _, shards = virtual_bank
    path = str(runs/"timing-live-0-v1/complete.json")
    spec = json.loads(docs[path]["protocol"])
    spec["conditions"].append("d1")
    docs[path]["protocol"] = json.dumps(spec)
    with pytest.raises(AssertionError):
        r.load(runs, shards)


def test_complete_analysis_keeps_crossings_and_post_window_estimates_separate(virtual_bank):
    runs, _, _, shards = virtual_bank
    rows, outcomes, _ = r.load(runs, shards)
    result = r.analyze(rows, outcomes, np.array([43000, 43100]), policies(), repetitions=10)
    assert result["overall"]["cells"] == 270
    assert result["prior_combinations"]["conditions"] == ["d4-low", "d2-high"]
    assert result["reverse_crossings"]["conditions"] == ["d2-low", "d4-high"]
    assert result["overall"]["qualified_layouts"] == 54
    histogram = np.asarray(result["overall"]["after_12_estimator"]["estimates_by_condition_and_offset"])
    assert histogram.shape == (5, 5, 5)
    np.testing.assert_array_equal(histogram.sum(2), np.full((5, 5), 54))
    assert result["cross"]["fixed_paired_vs_target_only"]["given_delay"]["mean"] == 1.
