"""Distinguish forecasting video disagreement from improving a prediction.

The model sees only an initial frame, a proposed video and commands. It
learns the reliability of the imagined image change, conditional on each
input group. The scalar optimal attenuation can be calculated from three
distances. Evaluate the corrected prediction without rendering intermediate
images. A separate discrete test chooses an existing forecast or observation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from reliability_capture import sha
from reliability_transfer import (TREES, SEED, state_features, permitted, part,
                                  source, alternatives)
from reliability_plan import plan as transfer_plan
from reliability_ranking import summarize, group_matrix, VIEWS, scalar
from response_score import stable_mix

VARS = ("state", "command", "video", "combined", "amount", "wrist", "command_amount")
METHODS = ("current", "praxis", "fixed", "scalar")+VARS
PAIRS = (("praxis", "current"), ("fixed", "praxis"), ("scalar", "fixed"),
         ("combined", "fixed"), ("combined", "command"), ("command_amount", "command"),
         ("command_amount", "combined"), ("amount", "combined"), ("wrist", "combined"),
         ("video", "combined"))
METRICS = ("forecast", "movement", "adjusted", "choice", "strength")
RESPONSE = ("loss", "persistence")


def plan(root):
    out = root/"reliability-analysis"
    spec = dict(parent=transfer_plan(root), code=sha(__file__), training="One observed outcome per H100 call.",
        access="A new proposal, command, initial observations and predicted image change. No later measurements.",
        question="Does the predicted amount of visual change explain the improved reliability forecast?",
        metrics=METRICS, observations="Average three times and both views, then absolute error in predicted MSE.",
        independent="Fit a second estimator of actual movement relative to the current image. The truth is independent of the imagined video.",
        change="Calibrate P-I with the empirical least-squares coefficient for Y-I. Fit each view and time separately.",
        controls="Static observation, full forecast, one fixed scale per view and time, and a common scalar.",
        choice="Evaluate a hard switch between the unmodified forecast and the initial image.",
        scope="Exploratory follow-up on H100. Evaluate on new tasks after collection is complete. "
              "This comparison measures performance on pixels, with no conclusion about goal value.",
        methods=METHODS, pairs=PAIRS, trees=TREES, seed=SEED)
    path = out/"adjust-plan.json"
    msg = json.dumps(spec, sort_keys=True, indent=2)+"\n"
    if path.exists() and path.read_text()!=msg:
        raise ValueError("Changed adjustment analysis")
    if not path.exists():
        path.write_text(msg)
    return sha(path)


def overlap(d):
    return .5*(d["persistence"]+d["movement"]-d["loss"])


def ratio(inner, magnitude):
    if (inner.shape != magnitude.shape or np.any(magnitude < 0.)
            or not np.isfinite([inner, magnitude]).all()):
        raise ValueError("Require comparable image changes")
    raw = np.divide(inner, magnitude, out=np.zeros_like(inner, dtype=float), where=magnitude > 0.)
    return raw.clip(0.,1.)


def metric(d, alpha):
    """Pixel MSE of current + alpha*(forecast - current) against observed."""
    if not np.isfinite(alpha).all() or np.any((alpha < 0.) | (alpha > 1.)):
        raise ValueError("Keep interpolation weights between zero and one")
    z = d["persistence"]+alpha**2*d["movement"]-2.*alpha*overlap(d)
    if not np.isfinite(z).all() or z.min() < -1.e-7:
        raise ArithmeticError("Negative video discrepancy")
    return np.maximum(z, 0.)


def features(x):
    inp, _ = state_features(x)
    n = len(x["palm"])
    movement = x["movement"].reshape(n, 6)
    inp["amount"] = np.column_stack((inp["state"], movement))
    inp["wrist"] = np.column_stack((inp["state"], x["movement"][:, :, 1]))
    inp["command_amount"] = np.column_stack((inp["command"], movement))
    if tuple(inp) != ("state", "video", "command", "combined", "amount", "wrist", "command_amount"):
        raise ValueError("Check feature groups")
    return inp


def weights(d):
    return stable_mix(d["task"], d["scene"], len(d["scene"]))


def algorithm(x, y, w):
    return ExtraTreesRegressor(n_estimators=TREES, max_features=.55, min_samples_leaf=4,
        random_state=SEED, n_jobs=1).fit(x, y, sample_weight=w)


def fit(d, cases):
    if len(d["scene"]) != 1021 or set(d["split"]) != {"train"}:
        raise ValueError("Expected the recorded training experiences")
    for x in cases.values():
        if set(x["scene"]) & set(d["scene"]):
            raise ValueError("Training data in the evaluation set")
    w = weights(d)
    a = overlap(d).reshape(len(w), -1)
    b = d["movement"].reshape(len(w), -1)
    numer = (a*w[:,None]).sum(0)
    denom = (b*w[:,None]).sum(0)
    fixed = ratio(numer, denom).reshape(3,2)
    scalar = ratio(numer.sum(), denom.sum())
    inputs = features(permitted(d))
    queries = {tag: features(permitted(x)) for tag,x in cases.items()}
    shapes = {tag: x["movement"].shape for tag,x in cases.items()}
    factors = {tag: dict(current=np.zeros(s), praxis=np.ones(s),
                        fixed=np.broadcast_to(fixed, s), scalar=np.full(s, scalar)) for tag,s in shapes.items()}
    predicted = {tag:{} for tag in cases}
    for k in VARS:
        train = inputs[k]
        predictions = [algorithm(train, d[z].reshape(len(w), -1), w*64.) for z in RESPONSE]
        for tag in queries:
            predicted[tag][k] = [m.predict(queries[tag][k]).reshape(shapes[tag]) for m in predictions]
        # The squared loss is proportional to image motion times the squared
        # coefficient error. Avoid fitting on zero movement with zero target.
        for j in range(6):
            keep = b[:,j] > 0.
            target = a[keep,j]/b[keep,j]
            if keep.sum() < 100:
                raise ValueError("Too few recorded motions")
            model = algorithm(train[keep], target, w[keep]*b[keep,j])
            for tag, q in queries.items():
                f = factors[tag].setdefault(k, np.empty(shapes[tag]))
                f.reshape(len(f), 6)[:,j] = model.predict(q[k]).clip(0.,1.)
        print("Completed", k, flush=True)
    return factors, predicted


def statistics(d, factors, predictions):
    values = {}
    tag, = set(d["split"])
    groups, matrix = group_matrix(d["task"], d["scene"], d["task"] if tag == "held" else d["scene"])
    for view in VIEWS[:3]:
        scores = {}
        for key, alpha in factors.items():
            current = scalar(d["persistence"], view)
            praxis = scalar(d["loss"], view)
            z = {}
            z["adjusted"] = scalar(metric(d, alpha), view)
            z["choice"] = scalar(metric(d, (alpha > .5).astype(float)), view)
            z["strength"] = scalar(alpha, view)
            if key in predictions:
                pred, observed = predictions[key]
                z["forecast"] = abs(scalar(pred, view)-praxis)
                z["movement"] = abs(scalar(observed, view)-current)
            scores[key] = z
        for a,b in PAIRS:
            scores[a+"-"+b] = {k:v-scores[b][k] for k,v in scores[a].items() if k in scores[b]}
        scores["hindsight"] = dict(adjusted=scalar(metric(d,ratio(overlap(d),d["movement"])), view),
                                   choice=scalar(np.minimum(d["loss"],d["persistence"]), view))
        values[view] = summarize(scores, matrix, True)
    return groups, values


def run(root, mode):
    protocol = plan(root)
    print("Protocol", protocol, flush=True)
    if mode == "plan":
        return
    s = source(root)
    if mode == "h100":
        cases = {tag: part(s, tag) for tag in ("pilot","eval")}
    else:
        cpu = part(alternatives(root, True), "held")
        cases = dict(held={k:v[np.arange(len(v))%5!=4] for k,v in cpu.items()})
        if len(cases["held"]["scene"]) != 384:
            raise ValueError("Require every new task")
    factors, pred = fit(part(s, "train"), cases)
    out = root/"reliability-analysis"
    for tag,d in cases.items():
        units, result = statistics(d,factors[tag],pred[tag])
        report = dict(spec=protocol, groups=units.tolist(), calls=len(d["scene"]), stats=result)
        np.savez_compressed(out/("adjust-"+tag+".npz"), spec=protocol, scene=d["scene"],
                            task=d["task"], call=d["call"], **factors[tag],
                            **{k+"_pred":np.stack(y) for k,y in pred[tag].items()})
        (out/("adjust-"+tag+".json")).write_text(json.dumps(report, indent=1, allow_nan=False)+"\n")
        print(tag,len(d["scene"]),{k: round(result["both"][k]["adjusted"][0],3) for k in METHODS})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("mode", choices=("h100","held","plan"))
    a = p.parse_args()
    run(a.root, a.mode)
