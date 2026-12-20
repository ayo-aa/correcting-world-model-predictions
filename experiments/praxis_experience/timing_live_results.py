"""Evaluate earlier timing information with a common post-window estimator.

All labels require matching native collection manifests and CPU replay audits.
The initial offset is chosen from earlier experience. Every branch subsequently
uses its own twelve target observations through the same target-only estimator.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import timing_live as live
from contact_scenes import plan as scene_plan
from paired_layouts import Paired
from timing_behavior import FOCUS, bank

CONDITIONS = tuple(live.DEFAULT_CONDITIONS)
STRATA = {"overall": CONDITIONS,
          "cross": ("d4-low", "d2-high", "d2-low", "d4-high"),
          "prior_combinations": ("d4-low", "d2-high"),
          "reverse_crossings": ("d2-low", "d4-high"),
          **{name: (name,) for name in CONDITIONS}}


def read(path):
    return json.loads(path.read_text())


def load(runs, shards=9):
    """Load the original 54 layouts and all 25 audited branches per layout.

    This function reads live outcomes. Call it only for an authorized evaluation.
    """
    if shards < 1:
        raise ValueError("A positive shard count is required")
    source, panel = runs/"contact-scenes-v1", runs/"contact-test-v1"
    records, results, provenance = {}, {}, {}
    shared = None
    for part in range(shards):
        case = runs/f"timing-live-{part}-v1"
        audited = runs/f"timing-live-{part}-audit-v1"
        raw, audit = read(case/"complete.json"), read(audited/"complete.json")
        allocation = read(case/"plan.json")
        spec = json.loads(raw["protocol"])
        assert spec == audit["protocol"] == allocation["protocol"]
        assert spec["format"] == "timing-live-first-window-v1"
        assert (spec["part"], spec["total"]) == (part, shards)
        assert set(spec["conditions"]) == set(CONDITIONS) and spec["offsets"] == list(range(5))
        assert spec["roles"] == ["test"] and all(spec[k] is None for k in ("scenes", "tasks", "limit"))
        common = {k: v for k, v in spec.items() if k != "part"}
        if shared is None:
            shared = common
        assert common == shared
        expected, protocol = live.allocation(source, panel, spec["roles"], spec["conditions"],
            spec["offsets"], part, shards, spec["scenes"], spec["tasks"], spec["limit"])
        assert protocol == spec and expected == allocation["assigned"]
        assert len(expected) == len(raw["rows"])
        assert audit["rows"] == raw["rows"] and audit["source"] == live.sha(case/"complete.json")
        assert audit["program"] == live.sha(Path(__file__).with_name("audit_timing_live.py"))
        provenance[case.name] = live.sha(case/"complete.json")
        provenance[audited.name] = live.sha(audited/"complete.json")
        for entry, row in zip(expected, raw["rows"], strict=True):
            parent, original, trigger = live.setup(source, panel, entry)
            assert (row["scene"], row["task"], row["role"], row["source"], row["tick"]) == (
                parent["scene"], parent["task"], parent["role"], entry["file"], trigger)
            assert row["scene"] not in records
            records[row["scene"]] = row
            assert len(row["paths"]) == (0 if trigger is None else 25)
            cells = {}
            for item, (name, delay, mu, offset) in zip(row["paths"], spec["cells"] if trigger is not None else [], strict=True):
                assert item["file"] == live.filename(row["scene"], name, offset)
                path = case/item["file"]
                assert live.sha(path) == item["sha"]
                with np.load(path, allow_pickle=False) as z:
                    meta = json.loads(str(z["metadata"]))
                    data = {k: z[k] for k in z.files if k != "metadata"}
                assert meta["protocol"] == raw["protocol"] and meta["source"] == entry["file"]
                verified = live.check(meta, data, parent, original, trigger, delay, mu, offset)
                assert dict(verified, condition=name, file=path.name, sha=item["sha"]) == item
                assert (name, offset) not in cells
                cells[name, offset] = verified
            results[row["scene"]] = cells
    desired = {(task, scene) for role, task, scene in scene_plan() if role == "test"}
    assert len(desired) == len(records) == 54
    assert {(r["task"], r["scene"]) for r in records.values()} == desired
    ordered = [records[k] for k in sorted(records)]
    arrays = {name: np.zeros((54, 5, 5), dtype=float) for name in
              ("success", "retained_lower", "retained_upper", "continuous_lower", "continuous_upper",
               "late_success", "target_estimate_correct")}
    arrays["target_estimate"] = np.full((54, 5, 5), -1, dtype=np.int64)
    arrays["qualified"] = np.array([r["tick"] is not None for r in ordered])
    assert arrays["qualified"].all(), "This prespecified 54-layout evaluation requires all recorded triggers"
    for i, row in enumerate(ordered):
        for j, name in enumerate(CONDITIONS):
            delay = live.CONDITIONS[name][0]
            for offset in range(5):
                if row["tick"] is None:
                    # A missing intervention contributes zero to paired gains.
                    continue
                item = results[row["scene"]][name, offset]
                arrays["success"][i, j, offset] = item["success"]
                arrays["late_success"][i, j, offset] = item["late_success"]
                arrays["target_estimate"][i, j, offset] = item["estimate"]
                arrays["target_estimate_correct"][i, j, offset] = item["estimate"] == delay
                for name_out, field in (("retained", "retained"), ("continuous", "continuous_retention")):
                    arrays[name_out+"_lower"][i, j, offset] = bool(item[field]) if item[field] is not None else 0.
                    arrays[name_out+"_upper"][i, j, offset] = (1. if item["late_success"] else
                                                           bool(item[field]) if item[field] is not None else 0.)
    return ordered, arrays, provenance


def score(y, probabilities):
    """Expected realized success, retaining source, target and condition axes."""
    assert y.ndim == probabilities.ndim == 3
    assert y.shape[1:] == probabilities.shape[1:]
    assert np.isfinite(y).all() and np.isfinite(probabilities).all()
    assert (probabilities >= 0).all()
    np.testing.assert_allclose(probabilities.sum(2), 1.)
    return np.einsum("sca,tca->stc", probabilities, y)


def probabilities(policy, delays, mode="matched"):
    delays = np.asarray(delays, dtype=int)
    assert policy.ndim == 3 and policy.shape[1:] == (5, 5)
    if mode == "matched":
        return policy[:, delays]
    if mode == "reversed":
        return policy[:, 4-delays]
    if mode == "swap_2_4":
        return policy[:, np.where(delays == 2, 4, np.where(delays == 4, 2, delays))]
    if mode == "no_information":
        # Freeze the overall marginal before stratification: d=0,2,2,4,4.
        # Subgroup analyses therefore retain exactly the same control policy.
        marginal = [live.CONDITIONS[c][0] for c in CONDITIONS]
        return np.repeat(policy[:, marginal].mean(1, keepdims=True), len(delays), axis=1)
    raise ValueError(mode)


def paired_report(difference, statistic, sources):
    report = statistic.report(difference)
    report["by_source"] = {str(s): float(difference[i] @ statistic.target) for i, s in enumerate(sources)}
    report["by_source_family"] = {str(g): float(np.mean([report["by_source"][str(s)]
        for s in sources if s//100 == g])) for g in np.unique(sources//100)}
    return report


def contrasts(y, p, q, statistic, sources):
    """Paired expected gains, with coupling bounds for randomized action draws."""
    a, b = score(y, p), score(y, q)
    difference = (a-b).mean(2)
    gains = (np.maximum(a-b, 0.).mean(2), np.minimum(a, 1.-b).mean(2))
    losses = (np.maximum(b-a, 0.).mean(2), np.minimum(b, 1.-a).mean(2))
    disagreement = (1.-np.minimum(p, q).sum(2), 1.-np.maximum(p+q-1., 0.).sum(2))
    return dict(**paired_report(difference, statistic, sources),
                win_rate_bounds=[statistic.mean(v) for v in gains],
                loss_rate_bounds=[statistic.mean(v) for v in losses],
                action_disagreement_bounds=[float((statistic.source[:, None]*v).sum()/p.shape[1])
                                            for v in disagreement],
                coupling="Marginal action probabilities identify expected gains; joint win/loss counts are bounded")


def summarize(y, extras, delays, policies, sources, tasks, repetitions=20000, fixed_offset=0):
    """Success is primary; retention uses explicit censoring bounds."""
    assert y.ndim == 3 and y.shape[2] == 5 and len(delays) == y.shape[1]
    assert 0 <= fixed_offset <= 4
    table = Paired(sources//100, tasks, repetitions=repetitions)
    s, conditions = len(sources), len(delays)
    fixed = {f"fixed_{k}": np.broadcast_to(np.eye(5)[k], (s, conditions, 5)) for k in range(5)}
    fixed["given_delay"] = np.broadcast_to(np.eye(5)[delays], (s, conditions, 5))
    means = {name: table.mean(score(y, p).mean(2)) for name, p in fixed.items()}
    full = y.max(2).mean(1)
    shared = y.mean(1).max(1)
    best_fixed = max(range(5), key=lambda k: means[f"fixed_{k}"])
    result = dict(assigned_layouts=len(y), cells=int(np.prod(y.shape[:2])), fixed_rates=means,
        bounds=dict(common_action=float(table.target @ shared), informed=float(table.target @ full),
                    information_gap=float(table.target @ (full-shared)),
                    best_fixed_offset=best_fixed, best_fixed_rate=means[f"fixed_{best_fixed}"],
                    interpretation="Hindsight bounds for this menu and the common after-12 feedback rule"),
        reference_offset=fixed_offset, methods={})
    result["fixed_paired_vs_target_only"] = {name: contrasts(y, p, fixed["fixed_0"], table, sources)
                                             for name, p in fixed.items()}
    direct = probabilities(policies["exact_direct_first"], delays)
    focus = ["exact_"+name for name in FOCUS]
    for name in focus:
        p = probabilities(policies[name], delays)
        achieved = score(y, p).mean(2)
        entry = dict(success_rate=table.mean(achieved), expected_successes=table.mean(achieved)*len(y)*conditions,
            paired={"target_only_after_12": contrasts(y, p, fixed["fixed_0"], table, sources),
                    "prespecified_fixed": contrasts(y, p, fixed[f"fixed_{fixed_offset}"], table, sources),
                    "measured_prior_first": contrasts(y, p, direct, table, sources)})
        for mode in ("reversed", "swap_2_4", "no_information"):
            q = probabilities(policies[name], delays, mode)
            entry["paired"][mode] = contrasts(y, p, q, table, sources)
            entry[mode+"_success_rate"] = table.mean(score(y, q).mean(2))
        entry["noise_success_rate"] = table.mean(score(y, probabilities(
            policies[name.replace("exact_", "noise_", 1)], delays)).mean(2))
        entry["endpoints"] = {key: table.mean(score(value, p).mean(2)) for key, value in extras.items()}
        for base in ("retained", "continuous"):
            lo = score(extras[base+"_lower"], p).mean(2)-score(extras[base+"_upper"], fixed["fixed_0"]).mean(2)
            hi = score(extras[base+"_upper"], p).mean(2)-score(extras[base+"_lower"], fixed["fixed_0"]).mean(2)
            entry[base+"_gain_bounds_vs_target_only"] = [table.mean(lo), table.mean(hi)]
        result["methods"][name] = entry
    acquisition = {}
    for kind in ("direct", "sparse", "recurrent", "readout"):
        for option in ("first", "informative", "pregrasp", "uniform"):
            a, b = (probabilities(policies[f"exact_{kind}_{q}"], delays) for q in ("learned", option))
            acquisition[f"{kind}_learned_minus_{option}"] = contrasts(y, a, b, table, sources)
    result["acquisition"] = acquisition
    return result


def analyze(rows, outcomes, sources, policies, repetitions=20000, fixed_offset=0):
    tasks = np.asarray([r["task"] for r in rows])
    assert set(sources).isdisjoint(r["scene"] for r in rows)
    result = {}
    for name, conditions in STRATA.items():
        index = [CONDITIONS.index(c) for c in conditions]
        y = outcomes["success"][:, index]
        extras = {k: outcomes[k][:, index] for k in ("retained_lower", "retained_upper",
            "continuous_lower", "continuous_upper", "late_success", "target_estimate_correct")}
        result[name] = summarize(y, extras, [live.CONDITIONS[c][0] for c in conditions], policies,
                                sources, tasks, repetitions, fixed_offset)
        result[name]["conditions"] = list(conditions)
        result[name]["qualified_layouts"] = int(outcomes["qualified"].sum())
        result[name]["denominator_note"] = "All 54 assigned layouts qualify; conditions and sources are paired"
        estimate = outcomes["target_estimate"][:, index]
        result[name]["after_12_estimator"] = dict(
            estimates_by_condition_and_offset=[[[int((estimate[:, j, a] == k).sum()) for k in range(5)]
                                               for a in range(5)] for j in range(len(index))],
            description="Computed separately in each branch after its first 12 actual target observations")
    return result


def run(runs, choices, dest, shards=9, repetitions=20000, fixed_offset=0):
    sources, policies = bank(runs, choices)
    rows, outcomes, hashes = load(runs, shards)
    report = dict(choices=live.sha(choices/"complete.json"), panels=hashes,
        code={f: live.sha(Path(__file__).with_name(f)) for f in
              ("timing_live_results.py", "timing_live.py", "audit_timing_live.py", "paired_layouts.py",
               "timing_behavior.py", "timing_memory.py")},
        protocol=dict(primary="overall paired success",
            sample="54 previously inspected development layouts across nine fixed tasks",
            intervals="95% pointwise intervals; secondary method and subgroup comparisons are exploratory",
            scope="Uncertainty over layouts within these fixed source families and target tasks",
            source_weighting="equal within each of two source families",
            target_weighting="equal layouts within each fixed task; equal tasks", repetitions=repetitions,
            fixed_offset=fixed_offset, bootstrap="paired source and target layouts stratified within fixed families/tasks",
            after_12="Every branch uses its own first-window observations in the same target-only estimator",
            initial="Earlier-source estimates choose only the first twelve finger commands",
            reversed="4-d; d=2 is unchanged", swap_2_4="2 and 4 exchanged; 0 unchanged",
            no_information="independent source condition with the frozen overall d=0,2,2,4,4 mixture",
            retention="Lower/upper bounds censor successful episodes without a +15 check",
            hindsight="Descriptive ceilings; no action or model is selected using them"),
        results=analyze(rows, outcomes, sources, policies, repetitions, fixed_offset))
    with dest.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runs", "choices", "dest"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--shards", type=int, default=9)
    parser.add_argument("--repetitions", type=int, default=20000)
    parser.add_argument("--fixed-offset", type=int, choices=range(5), default=0,
                        help="Prespecified fixed comparator; never selected on live outcomes")
    run(**vars(parser.parse_args()))
