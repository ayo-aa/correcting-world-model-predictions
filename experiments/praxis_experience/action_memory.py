"""Measure whether a richer response learned from previous interventions helps.

Use the same eight source episodes and the same seven executions in each.
Estimate one common gain, three separate gains, or all nine first derivatives.
A second-order term captures asymmetric motion in the six source trials.
The target is a different task, with neither action outcomes nor observations
after the current decision available to the learner. Evaluate every method
on the same eight proposals and the same directional and distance goals.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np

from arm_branches import BASE, PROBES
from arm_coupling import tool
from arm_data import prepare
from episodic_memory import make_prior
from memory_decisions import COSTS, distribute, loss, regret, effects
from native_readout import uncertainty
from surface_analysis import sha
from tracker_analysis import read_points


BANKS = ("current", "forecast", "taps", "full", "full_video")
CONTRASTS = (("gain", "matrix"), ("nominal", "matrix"), ("gain", "axes"),
             ("axes", "matrix"), ("matrix", "quadratic"), ("matrix", "median"),
             ("one", "gain"), ("one", "matrix"), ("matrix", "clipped"),
             ("matrix", "shrink"), ("nominal", "median"), ("nominal", "one"),
             ("gain", "median"), ("finger_end", "matrix"), ("matrix", "time_gate"))
RISK = ("gain", "matrix", "quadratic", "clipped")
SPLITS = ("pilot", "eval", "rotation")


def coefficients(positions, step):
    """Return the observed derivative and the even part of the response.

    The orientation and gripper trajectory are identical in the six translation
    trials. The two timing trials are deliberately withheld from the source.
    """
    if positions.shape[-2:] != (6, 3) or step.shape != positions.shape:
        raise ValueError("Six position probes expected")
    op = step[..., ::2, :]-step[..., 1::2, :]
    np.testing.assert_allclose(op, np.broadcast_to(24.*np.eye(3), op.shape), atol=.0002)
    np.testing.assert_allclose(step[..., ::2, :]+step[..., 1::2, :], 0., atol=.0002)
    diag = np.diagonal(op, axis1=-2, axis2=-1)[..., :, None]
    matrix = (positions[..., ::2, :]-positions[..., 1::2, :])/diag
    even = (positions[..., ::2, :]+positions[..., 1::2, :])/2.
    return matrix, even


def build(changes, matrix, even, grip):
    """Predict a distribution, keeping each episode as a separate possibility."""
    assert matrix.shape == even.shape and matrix.shape[0] == len(changes)
    diag = np.diagonal(matrix, axis1=-2, axis2=-1)
    gain = diag.mean(axis=-1)[..., None, None]*np.eye(3)
    axes = diag[..., None]*np.eye(3)
    estimates = dict(gain=gain, axes=axes, matrix=matrix,
                     clipped=np.clip(gain, 0., 1.),
                     shrink=.75*gain+.25*matrix)
    out = {key: np.einsum("nai,nkij->nkaj", changes, m) for key, m in estimates.items()}
    nonlinear = np.einsum("nai,nkij->nkaj", np.minimum((changes/12.)**2, 1.), even)
    out["quadratic"] = out["matrix"]+nonlinear
    out["median"] = np.median(out["matrix"], axis=1, keepdims=True)
    opening = (grip[:, 0] > .5) & (grip[:, -1] < .5)
    out["time_gate"] = np.where(opening[:, None, None, None], 0., out["matrix"])
    return out


def responses(t, bank, prior, key):
    rows = bank["rows"]
    other = bank["indices_"+key]
    assert np.all(t.p.task[other] != t.p.task[rows, None])
    assert np.all(t.p.split[other] == "train")
    assert np.all(t.p.seed[other] != t.p.seed[rows, None])
    assert all(len(set(g)) == 8 for g in t.p.group[other])
    np.testing.assert_array_equal(bank["obj"], prior.chosen[rows])
    obj = prior.chosen[other]
    assert np.all(prior.usable[other]) and np.all(prior.usable[rows])
    assert np.all(t.mask[other, obj])
    # Rows from the source trials are selected explicitly before accessing labels.
    ref = t.trial.support[other, BASE, 0, obj]
    origin = t.y[other, BASE, :6, obj]-ref[..., None, :]
    u = tool(t.arm[:, :, 11])
    raw = 1000.*(u[:, len(PROBES):]-u[:, :1])
    probe = raw[other, :6]
    fit = coefficients(origin, probe)
    motion = raw[rows]
    grip = t.p["commands"][rows, :12, -1]
    predictions = build(motion, *fit, grip)
    predictions.update(nominal=motion[:, None], finger_end=motion[:, None]*bank["finger_end"][:, None, None, None],
                       one=motion[:, None]*bank[key][:, None, None, None])
    assert all(np.isfinite(a).all() and a.shape[2:] == (8, 3) for a in predictions.values())
    return predictions, fit


def summarize(raw, bank, pairs):
    ids = np.unique(bank["group"])
    rows = [np.flatnonzero(bank["group"] == i) for i in ids]
    seed, task = [np.array([bank[k][x[0]] for x in rows]) for k in ("scene", "task")]
    means = {k: np.array([v[ix].mean() for ix in rows]) for k, v in raw.items()}
    res = {}
    for label in ("all", *np.unique(task)):
        use = np.ones_like(seed, bool) if label == "all" else task == label
        res[str(label)] = dict(mean={k: float(v[use].mean()) for k, v in means.items()},
                               gains={a+"-"+b: uncertainty(seed[use], means[a][use]-means[b][use])
                                      for a, b in pairs})
    return res


def policies(prediction, objective):
    """Compare choosing for the predicted mean with averaging costs over memory."""
    cost = {k: loss(v.mean(1), objective) for k, v in prediction.items()}
    for k in RISK:
        a = prediction[k]
        assert a.shape[1] == 8
        z = np.stack([loss(b, objective) for b in a.transpose(1, 0, 2, 3)]).mean(0)
        if objective == "direction":
            np.testing.assert_allclose(z, cost[k], rtol=1.e-12, atol=1.e-9)
            z = cost[k]
        cost[k+"_risk"] = z
    return {k: distribute(v, cost["nominal"]) for k, v in cost.items()}

def run_one(t, bank, prior, key):
    pred, (matrix, even) = responses(t, bank, prior, key)
    policies_by_task = {c: policies(pred, c) for c in COSTS}
    _, _, y = effects(t, bank)
    actual = y[:, ::2]-y[:, 1::2]
    errors = {}
    for k, outcomes in pred.items():
        m = outcomes.mean(1)
        errors[k] = np.linalg.norm(m[:, ::2]-m[:, 1::2]-actual, axis=-1)
    np.testing.assert_allclose(errors["one"], bank["error_"+key], atol=1.e-10)
    output = dict(estimate=summarize(errors, bank, CONTRASTS))
    keep = dict(matrix=matrix, even=even, target=y, predictions=pred["matrix"].mean(1),
                **{k: v for k, v in bank.items() if k in ("group", "rows", "scene", "task", "call")})
    for name, values in errors.items():
        keep["error_"+name] = values
    contrasts = CONTRASTS+tuple((k, k+"_risk") for k in RISK)+(("nominal", "matrix_risk"),)
    for kind, choices in policies_by_task.items():
        truth = loss(y, kind)
        raw = {k: regret(truth, z) for k, z in choices.items()}
        output[kind] = summarize(raw, bank, contrasts)
        output[kind]["decisions"] = {}
        for a, b in contrasts:
            diff = raw[a]-raw[b]
            output[kind]["decisions"][a+"-"+b] = dict(total=int(diff.size),
                changed=int(np.any(choices[a] != choices[b], axis=2).sum()),
                better=int((diff > 1.e-6).sum()), worse=int((diff < -1.e-6).sum()))
        for k, v in raw.items():
            keep[kind+"_"+k] = v
    return output, keep


def plan(root, out):
    inputs = root/"retrieval-controls"
    desc = dict(purpose="Explore consequences of the shared response constraint in earlier memory experiments",
        source="Seven source executions per retrieved decision. Six signed shifts and the original.",
        comparison="Use the same paired shifts to estimate a common gain or the full response matrix.",
        main="Matrix versus common gain for 3D prediction and loss on 6 mm shifts.",
        standard="Every method must also be compared to the raw command coordinates.",
        key="Use geometry and the initial cameras. Test additional retrieval keys separately.",
        inference="Average over decisions within recorded episodes. Resample the paired scene IDs.",
        alternatives="Each source task excludes all examples of the target task and target layouts in that fold.",
        banks=BANKS, metrics=COSTS, pairs=CONTRASTS, risk=RISK,
        source_data={s: sha(inputs/f"point-{s}.npz") for s in SPLITS},
        sources={k: sha(Path(__file__).with_name(k)) for k in
                 ("action_memory.py", "memory_controls.py", "memory_decisions.py", "arm_data.py")})
    out.mkdir(exist_ok=True, parents=True)
    file = out/"protocol.json"
    text = json.dumps(desc, sort_keys=True, indent=2)+"\n"
    if file.exists() and file.read_text() != text:
        raise ValueError("Action memory protocol changed")
    file.write_text(text)
    return sha(file)


def main(root, out, check):
    print("Plan", plan(root, out), flush=True)
    if check:
        return
    t = prepare(root, 12)
    prior = make_prior(t.p, t.mask, *read_points(t.p, root/"colors"))
    for split in SPLITS:
        with np.load(root/"retrieval-controls"/f"point-{split}.npz") as d:
            bank = {k: d[k] for k in d.files}
        for k in BANKS:
            results, save = run_one(t, bank, prior, k)
            dst = out/(split+"-"+k)
            np.savez_compressed(dst.with_suffix(".npz"), **save)
            dst.with_suffix(".json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")
            print(split, k, results["shift_6"]["all"]["gains"]["gain-matrix"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--plan", action="store_true")
    a = p.parse_args()
    main(a.root, a.out, a.plan)
