"""Diagnose error after optimizing over the model's proposed movements.

In the matched comparison every method accepts the same weighted share of
positive expected improvements. Rank without outcome information. Fractional
acceptance of an exact tie means uniform randomization within that tie.
These diagnostics require the full evaluation set and do not run online.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import json
import numpy as np

from continuation_sanity import targets
import gentle_data
import motion_evaluation
from paired_score import plan, risk, contrasts
from partial_execution import sha
from recorded_motion import preparation
from response_memory import distances_to_goal
from response_score import stable_mix

FRACTIONS = (.25, .50, .75)
MAIN = ("mix", "video", "anchor", "uniform", "native")


def rank(primary, secondary, weights, share):
    """Preserve weights and average over ties at the acceptance boundary."""
    n = primary.size
    if (primary.shape != secondary.shape or primary.shape != weights.shape or not 0. <= share <= 1.
            or not np.isfinite([primary, secondary, weights]).all() or weights.min() < 0.
            or not np.isclose(weights.sum(), 1.)):
        raise ValueError("Check sorting scores and goal weights")
    order = np.lexsort((secondary.ravel(), primary.ravel()))
    a, b = primary.ravel()[order], secondary.ravel()[order]
    groups = np.cumsum(np.r_[False, (np.diff(a) != 0.) | (np.diff(b) != 0.)])
    sizes = np.bincount(groups, weights=weights.ravel()[order])
    before = np.r_[0., np.cumsum(sizes[:-1])]
    chosen = np.clip((share-before)/np.maximum(sizes, 1.e-15), 0., 1.)
    use = np.zeros(n)
    use[order] = chosen[groups]
    use = use.reshape(primary.shape)
    np.testing.assert_allclose((weights*use).sum(), share, atol=1.e-10)
    return use


def audit(test, sim, forecast, weights, actual):
    best = forecast.mean[:, :, 1:].argmin(2)+1
    delta = forecast.mean[:, :, 0]-risk.take(forecast.mean, best)
    shared = risk.take(forecast.shared, best)
    independent = risk.take(forecast.independent, best)
    gain = actual[:, :, 0]-risk.take(actual, best)
    harm = gain < -risk.TOLERANCE
    help_ = gain > risk.TOLERANCE
    any_harm = risk.take(sim.paired.any(3), best-1)
    opportunity = actual[:, :, 0]-actual.min(2)
    def mean(x):
        return float(np.sum(x*weights))
    result = {}
    def basic(g):
        return dict(share=mean(g), observed=mean(g*harm), predicted=mean(g*shared),
                    benefit=mean(g*help_), penalty=mean(g*np.maximum(-gain, 0.)),
                    net=mean(g*gain), distance=mean(opportunity)-mean(g*gain),
                    excess=mean(g*harm)-mean(g*shared), uncovered=mean(g*harm*~any_harm))
    result["all"] = basic(np.ones_like(gain))
    result["beyond_rules"] = basic(~any_harm)
    result["small_gain"] = basic(delta <= risk.MARGIN)
    result["large_gain"] = basic(delta > risk.MARGIN)
    result["hold_goal"] = basic(np.broadcast_to(np.arange(7)[None, :] == 0, gain.shape))
    contact = test["contact"]
    different = (contact[:, 1:] != contact[:, :1]).any(-1)
    result["contact"] = basic(different[np.arange(len(best))[:, None], best-1])
    for k, lower, upper in (("arm", 1, 6), ("arm_grip", 7, 18), ("grip", 19, 20), ("timing", 21, 22)):
        result[k] = basic((best >= lower) & (best <= upper))
    if not np.isclose(sum(result[k]["observed"] for k in ("arm", "arm_grip", "grip", "timing")),
                      result["all"]["observed"]):
        raise ValueError("Incomplete action partition")
    valid = delta > 0.
    result["positive"] = basic(valid)
    for name, score in (("gain", -delta), ("shared", shared), ("independent", independent)):
        for f in FRACTIONS:
            w = weights*valid
            if w.sum() == 0.:
                use = w.copy()
            else:
                use = rank(score, -delta, w/w.sum(), f)*valid
            result[f"{name}_{int(100*f)}"] = basic(use)
    return result


def report(root, size, phase):
    path = root/"feedback/risk"/f"n{size}"/phase
    _, _, book = motion_evaluation.data(root, phase)
    test = gentle_data.dataset(root, phase, book)
    with np.load(path/"beliefs.npz", allow_pickle=False) as f:
        assert str(f["spec"]) == plan(root)
        for k in ("task", "scene", "call", "cell", "body"):
            np.testing.assert_array_equal(f[k], test[k])
        fits = {k: f[k] for k in MAIN}
    n = len(test["task"])
    weights = stable_mix(test["task"], test["scene"], n)[:, None]*np.array([6]+[1]*6)[None]/12.
    x = motion_evaluation.visible(test, "spatial")
    possible = risk.mechanisms(x)
    for tag, goals in targets(preparation(test)).items():
        sim = risk.Forecast.build(possible, goals)
        actual = distances_to_goal(test["displacement"][:, None], goals)[:, 0]
        original = json.loads((path/(tag+".json")).read_text())["stats"]
        summary = {}
        for k, ps in fits.items():
            records = [audit(test, sim, sim.price(p), weights, actual) for p in ps]
            avg = {arm: {key: float(np.mean([r[arm][key] for r in records])) for key in v}
                   for arm, v in records[0].items()}
            np.testing.assert_allclose(avg["all"]["observed"], original[k]["proposed"]["mean"])
            np.testing.assert_allclose(avg["all"]["predicted"], original[k]["selected_risk_shared"]["mean"])
            np.testing.assert_allclose(avg["positive"]["distance"], original[k]["best_distance"]["mean"], atol=1.e-9)
            summary[k] = avg
        result = dict(code=sha(__file__), source=sha(path/"beliefs.npz"), goals=tag, measures=summary)
        (path/("audit-"+tag+".json")).write_text(json.dumps(result, indent=1, allow_nan=False)+"\n")
        print(tag, summary["mix"]["all"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("phase", choices=("source", "held", "pilot"))
    ap.add_argument("--size", type=int, choices=(16, 32, 64), default=64)
    a = ap.parse_args()
    report(a.root, a.size, a.phase)
