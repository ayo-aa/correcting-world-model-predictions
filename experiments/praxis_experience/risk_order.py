"""Measure calibration across ordered alternatives with fixed outcome thresholds.

The primary ranking uses the expected goal distance learned with mixed
practice. Every threshold and every simulation score uses that same ranking.
If several alternatives tie for a rank, a separate control averages over them.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from continuation_sanity import targets
from continuation_score import goal_average
import gentle_data
from inquiry_mix import crossed_interval
import motion_evaluation
from paired_score import plan as previous, risk
from partial_execution import sha
from recorded_motion import preparation
from response_memory import distances_to_goal
from response_score import grouped

TOLERANCES = (.5, 1., 2., 5., 10.)
FIELDS = ("observed", "predicted", "independent", "uncovered", "contact", "cost",
          "bias", "uncovered_fraction", "tied_observed", "tied_prediction", "ties")


def fixed_order(cost, belief, actual, contact):
    """Estimate rule-specific increments, holding the action ranking fixed."""
    n, g, a, m = cost.shape
    if actual.shape != (n, g, a) or belief.shape != (n, m) or contact.shape != (n, a-1):
        raise ValueError("Align the action, mechanism, and observed arrays")
    if not np.allclose(belief.sum(-1), 1.) or (belief < 0).any() or (not np.isfinite(cost).all()):
        raise ValueError("Invalid probability model")
    expected = np.einsum("ngak,nk->nga", cost, belief)
    index = np.argsort(expected[:, :, 1:], axis=2, kind="stable")
    axis = lambda z: np.take_along_axis(z, index, axis=2)
    tied = expected[:, :, 1:] == expected[:, :, 1:].min(-1, keepdims=True)
    observed = actual[:, :, 1:]-actual[:, :, :1]
    joint = cost[:, :, 1:, :]-cost[:, :, :1, :]
    separate = cost[:, :, 1:, :, None]-cost[:, :, :1, None, :]
    independent = belief[:, :, None]*belief[:, None, :]
    shared_contact = np.broadcast_to(contact[:, None], observed.shape)
    values = []
    for t in TOLERANCES:
        changed = observed > t
        prob = np.einsum("ngak,nk->nga", joint > t, belief)
        uncoupled = np.einsum("ngakl,nkl->nga", separate > t, independent)
        unsupported = ~(joint > t).any(-1)
        across = [goal_average(axis(z)) for z in (
            changed, prob, uncoupled, changed & unsupported, changed & shared_contact,
            np.maximum(observed, 0.), changed-prob, unsupported)]
        total = tied.sum(-1)
        boundary = [np.broadcast_to(goal_average(z)[:, None], (n, a-1)) for z in (
            (tied*changed).sum(-1)/total, (tied*prob).sum(-1)/total, total > 1)]
        values.append(np.stack(across+boundary, axis=-1))
    return np.stack(values, axis=1)


def plan(root):
    dest = root/"feedback/risk"
    design = dict(parent=previous(root), code=sha(__file__), tolerances_mm=TOLERANCES,
                  population="Mixed practice after 64 training episodes. Use the 22 nonoriginal proposals.",
                  ordering="Ascending expected cost. Use the first minimum and also uniform sampling among ties.",
                  primary="Difference in bias between winner and all. Preserve 1 mm as the original threshold.",
                  contacts="Check whether the simulated contact indicators differ from the unmodified proposal.",
                  limitations="Development analysis. The new-task outputs are reserved until the full sample.",
                  fields=FIELDS)
    p = dest/"order.json"
    msg = json.dumps(design, indent=2, sort_keys=True)+"\n"
    if p.exists() and p.read_text() != msg:
        raise ValueError("Changed design")
    if not p.exists():
        p.write_text(msg)
    return sha(p)


def run(root, phase):
    spec = plan(root)
    print("Protocol", spec, flush=True)
    if phase == "plan":
        return
    path = root/"feedback/risk/n64"/phase
    _, _, book = motion_evaluation.data(root, phase)
    test = gentle_data.dataset(root, phase, book)
    with np.load(path/"beliefs.npz", allow_pickle=False) as f:
        assert str(f["spec"]) == previous(root)
        for k in ("task", "scene", "call", "cell", "body"):
            np.testing.assert_array_equal(f[k], test[k])
        fits = f["mix"]
    x = motion_evaluation.visible(test, "spatial")
    possible = risk.mechanisms(x)
    contact = (test["contact"][:, 1:] != test["contact"][:, :1]).any(-1)
    for tag, goals in targets(preparation(test)).items():
        forecast = risk.Forecast.build(possible, goals)
        actual = distances_to_goal(test["displacement"][:, None], goals)[:, 0]
        data = np.stack([fixed_order(forecast.cost, p, actual, contact) for p in fits], axis=1)
        units, avg = grouped(test, data)
        z = avg.swapaxes(0, 1)
        assert z.shape == (len(fits), len(units), len(TOLERANCES), 22, len(FIELDS))
        overall = z.mean(3)
        win = z[:, :, :, 0]
        stats = {}
        for name, arr in (("all", overall), ("win", win), ("difference", win-overall)):
            v = arr.reshape(*arr.shape[:2], -1)
            stats[name] = dict(means=arr.mean((0, 1)).tolist(),
                               intervals=crossed_interval(v).reshape(*arr.shape[2:], 2).tolist())
        ref = json.loads((path/(tag+".json")).read_text())["stats"]["mix"]
        for stat, labels in (("all", ("base", "risk_shared", "risk_independent")),
                             ("win", ("proposed", "selected_risk_shared", "selected_risk_independent"))):
            np.testing.assert_allclose(stats[stat]["means"][TOLERANCES.index(1.)][:3],
                                       [ref[k]["mean"] for k in labels])
        np.savez_compressed(path/("order-"+tag+".npz"), units=units, groups=z, fields=FIELDS,
                            thresholds=TOLERANCES, spec=spec, method="mix")
        doc = dict(stats=stats, spec=spec, fields=FIELDS, thresholds=TOLERANCES)
        (path/("order-"+tag+".json")).write_text(json.dumps(doc, indent=1, allow_nan=False)+"\n")
        print(tag, np.round(win.mean((0, 1))[:, :3], 5), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("phase", choices=("plan", "source", "held", "pilot"))
    a = ap.parse_args()
    run(a.root, a.phase)
