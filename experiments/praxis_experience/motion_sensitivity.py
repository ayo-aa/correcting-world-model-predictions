"""Check whether grip changes matter and whether the decision uses that knowledge.

Use a 5 mm threshold and count every matched arm direction. All six directions
from a given context share its weight. A grip-insensitive competitor keeps
each arm path and prices all finger settings as if the original timing and grip
continued. Resolve ties in favor of the original proposal, then its finger plan.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

import gentle_data
import gentle_score
import motion_evaluation as evaluation
from motion_hypotheses import expected
from hypothesis_score import freeze as previous, targets, preparation
from partial_execution import sha

LIMIT = 5.
DIRECT = ("gate", "contact", "fall", "early-camera", "native", "one", "native-gain", "one-gain", "one-gain-video")
MIXTURE = ("windows-geometry", "change", "change-geometry", "change-video")


def protocol(root):
    out = root/"feedback/sensitivity"
    out.mkdir(exist_ok=True)
    body = dict(link=previous(root), code=sha(__file__), threshold=LIMIT, methods=DIRECT+MIXTURE,
                definition="The actual XYZ difference exceeds 5 mm between two grips on the same arm path.",
                count="Count every arm direction. Treat the set as repeated measures within scenes or tasks.",
                null="Always forecast a zero grip difference while preserving the original predictions for arm changes.",
                test="Also restrict the controller to these seven commands. Decompose achievable gains by action type.",
                interpretation="The threshold diagnoses a sparse response. The original 251 states informed the choice.",
                metrics="Report pooled precision, recall and rank statistics. Weight decision scores by tasks and scenes.")
    text = json.dumps(body, sort_keys=True, indent=2)+"\n"
    path = out/"plan.json"
    if not path.exists():
        path.write_text(text)
    if path.read_text() != text:
        raise ValueError("Changed sensitivity diagnostic")
    return sha(path)


def vector(y):
    if y.shape[-2:] == (25, 3):
        return y[..., 19:25, :]-y[..., 13:19, :]
    if y.shape[-2:] == (23, 3):
        return y[..., 13:19, :]-y[..., 7:13, :]
    raise ValueError("Unknown control experiment")


def insensitive(y):
    if y.shape[-2:] != (23, 3):
        raise ValueError("Only test the small commands")
    index = [0]+list(range(1, 7))*3+[0]*4
    return y[..., index, :]


def sizes(z):
    return np.linalg.norm(z, axis=-1)


def detection(truth, predicted, threshold=LIMIT):
    gold = sizes(truth) > threshold
    score = sizes(predicted)
    guessed = score > threshold
    error = sizes(predicted-truth)
    uncorrected = sizes(truth)
    tp = int((guessed & gold).sum())
    a = int(guessed.sum())
    b = int(gold.sum())
    def mean(x):
        return float(x.mean()) if x.size else 0.
    mixed = 0 < b < gold.size
    return dict(n=int(gold.size), actual=b, predicted=a, hit=tp, missed=b-tp, false=a-tp,
                precision=tp/max(a, 1), recall=tp/max(b, 1), prevalence=b/gold.size,
                average_precision=float(average_precision_score(gold.ravel(), score.ravel())) if mixed else 0.,
                auc=float(roc_auc_score(gold.ravel(), score.ravel())) if mixed else 0.,
                high=mean(error[gold]), low=mean(error[~gold]),
                baseline_high=mean(uncorrected[gold]), baseline_low=mean(uncorrected[~gold]),
                mean=mean(error), baseline=mean(uncorrected))


def methods(root, tag, phase, q):
    base = root/"feedback"
    first = base/"small" if tag == "small" else base
    second = base/"hypotheses"/tag
    for path, names in ((first, DIRECT), (second, MIXTURE)):
        with np.load(path/phase/"estimates.npz", allow_pickle=False) as f:
            for key in ("task", "scene", "call", "cell", "body"):
                np.testing.assert_array_equal(f[key], q[key])
            for name in names:
                if name in DIRECT:
                    yield name, f["y_"+name]
                else:
                    options = f["endpoints"]
                    yield name, np.stack([expected(options, w) for w in f["weight_"+name]])


def diagnostic(root, q, tag, phase, dest, spec):
    truth = q["displacement"]
    v = vector(truth)
    out = dest/tag
    out.mkdir(parents=True, exist_ok=True)
    stats = {}
    performance = {}
    pairs = []
    if tag == "small":
        goals = targets(preparation(q))
        # With true forecasts this is the attainable gain from the expanded menu.
        reference = gentle_score.assess(q, insensitive(truth), goals)
        performance["truth-arm"] = reference[None]
    for name, predictions in methods(root, tag, phase, q):
        rows = [detection(v, vector(guess)) for guess in predictions]
        stats[name] = dict(means={k: float(np.mean([r[k] for r in rows])) for k in rows[0]}, runs=rows)
        if tag == "small":
            restricted = np.stack([gentle_score.assess(q, insensitive(y), goals) for y in predictions])
            full = np.stack([gentle_score.assess(q, y, goals) for y in predictions])
            performance[name+"-arm"] = restricted
            performance[name] = full
            pairs.append((name+"-arm", name))
    if tag == "small":
        pairs.extend([("gate-arm", "one-gain"), ("gate-arm", "one-gain-arm"),
                      ("gate", "one-gain"), ("gate-arm", "gate")])
        columns = ("effect", "grip", "decision", "opportunity", "better", "worse", "cautious",
                   "cautious_worse", "other_decision", "cautious_better")
        details = evaluation.summarize(q, performance, tuple(dict.fromkeys(pairs)), gentle_score.NAMES, columns)
        (out/"choice.json").write_text(json.dumps(details, indent=1, allow_nan=False)+"\n")
        np.savez_compressed(out/"scores.npz", spec=spec, names=gentle_score.NAMES, **performance)
    (out/"sensitivity.json").write_text(json.dumps(stats, indent=1, allow_nan=False)+"\n")
    large = sizes(v) > LIMIT
    print(tag, int(large.sum()), "of", large.size, "matched directions at", int(large.any(1).sum()), "states")


def run(root, phase):
    spec = protocol(root)
    print("Protocol", spec)
    if phase == "plan":
        return
    _, _, q = evaluation.data(root, phase)
    b = gentle_data.dataset(root, phase, q)
    for tag, test in (("large", q), ("small", b)):
        diagnostic(root, test, tag, phase, root/"feedback/sensitivity"/phase, spec)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("phase", choices=("plan", "source", "pilot", "held"))
    args = ap.parse_args()
    run(args.root, args.phase)
