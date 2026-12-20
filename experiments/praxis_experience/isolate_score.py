"""Estimate grip and arm errors on four independently varied command families.

Every cell contains the same six directions crossed with two grip sequences.
The baseline pipeline varies both factors together. Refit on identical
training draws, check the original forecasts and recombine the four cells.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import json
import numpy as np

from partial_execution import sha
from continuation_learning import rows_for, TREES
import isolate_grip as crossing
import gentle_data
import motion_evaluation as evaluation
import motion_learner as learner
import motion_hypotheses as mix
from motion_sensitivity import protocol, detection
from response_data import PINCH

TREATMENTS = ("full12", "full6", "small12", "small6")
LEARNERS = ("gate", "fall", "native-gain", "one-gain", "one-gain-video", "one", "change", "change-geometry")
FOCUS = ("grip", "arm", "effect", "scale")
GROUPS = TREATMENTS+("arm_distance_full", "arm_distance_small", "grip_range_12", "grip_range_6", "interaction")
PAIRS = tuple(("fall", k) for k in LEARNERS if k != "fall")+(
    ("native-gain", "one-gain"), ("one-gain", "one-gain-video"), ("gate", "one-gain"))
NAMES = tuple(k+"_"+g for k in FOCUS for g in GROUPS)


def plan(root):
    out = root/"feedback/isolate"
    code = crossing.freeze(out/"archive")[0]
    assert code == crossing.freeze(out/"cross")[0]
    params = dict(base=protocol(root), replay=code, code=sha(__file__), conditions=TREATMENTS,
                  models=LEARNERS, pairs=PAIRS, metrics=NAMES, order=evaluation.SEEDS,
                  test="Keep identical arm commands when comparing the effect of the two grip changes.",
                  outcome="Predict XYZ differences for the six matched arm paths at each decision.",
                  estimate="Subtract methods within each cell. Compare the full and small grip changes holding arm amplitude fixed.",
                  arm="Compare opposite directions within only the two grip modes shared by the four cells.",
                  endogenous="The larger and smaller grip settings are full range versus plus or minus 0.10 with clipping.",
                  caveat="The two diagonal cells informed the design. Interpret in the context of the independent task results.")
    text = json.dumps(params, sort_keys=True, indent=2)+"\n"
    path = out/"checks.json"
    if not path.exists():
        path.write_text(text)
    if path.read_text() != text:
        raise ValueError("Altered comparison")
    return sha(path)


def load(root, phase, large, small):
    kind = "cross" if phase == "held" else "archive"
    spec = crossing.freeze(root/"feedback/isolate"/kind)[0]
    n = len(large["scene"])
    keys = ("task", "scene", "call", "cell")
    index = {k: j for j, k in enumerate(zip(*(large[k] for k in keys), strict=True))}
    assert len(index) == n
    for k in keys+("body", "split"):
        np.testing.assert_array_equal(large[k], small[k])
    if set(large["split"]) & {"train"}:
        raise ValueError("Only evaluation data are eligible")
    hits = np.zeros(n, dtype=bool)
    y = np.zeros((n, len(crossing.GRID), 3))
    ids = np.zeros(n, int)
    flags = np.zeros((n, len(crossing.GRID), 4), bool)
    for f in sorted((root/("isolate-"+kind)).glob("*.npz")):
        src = root/("cross" if kind == "cross" else "tapes")/f.name
        with np.load(f, allow_pickle=False) as r:
            assert str(r["protocol"]) == spec and bool(r["verified"]) and str(r["source"]) == sha(src)
            np.testing.assert_array_equal(r["actions"], crossing.GRID)
            obj = dict(r)
        for baseline in ("continuation", "small"):
            with np.load(root/(baseline+"-"+kind)/f.name, allow_pickle=False) as b:
                for key in ("initial", "call", "cell", "scene", "task", "tick", "objects", "source"):
                    np.testing.assert_array_equal(b[key], obj[key])
                for key in ("positions", "events", "contacts", "outcome"):
                    np.testing.assert_array_equal(b[key][:, 0], obj[key][:, 0])
        for j, key in enumerate(zip(obj["call"], obj["cell"], strict=True)):
            code = str(obj["task"]), int(obj["scene"]), *key
            if code not in index:
                continue
            i = index[code]
            assert not hits[i]
            hits[i] = True
            which = list(obj["objects"]).index(large["body"][i])
            pos = obj["positions"][j, :, :, which]
            np.testing.assert_array_equal(pos[:, 0], np.broadcast_to(pos[0, 0], pos[:, 0].shape))
            y[i] = 1000.*(pos[:, -1]-pos[:, 0])
            flags[i] = obj["events"][j].any(1)
            ids[i] = int(obj["job"])
    if not hits.all():
        raise ValueError(f"Missing {n-hits.sum()} proposals")
    np.testing.assert_array_equal(y[:, 0], large["nominal"])
    arm = np.concatenate((large["request"][:, :1], small["request"][:, 7:19], large["request"][:, 13:]), axis=1)
    grip = np.concatenate((large["finger"][:, :1], large["finger"][:, 13:], small["finger"][:, 7:19]), axis=1)
    for i, row in enumerate(large["cmd"]):
        u, g = crossing.schedule(row[9:21].astype("f4"))
        tip = u[..., :3].astype(float)+PINCH*u[..., [5, 8, 11]].astype(float)
        np.testing.assert_array_equal(arm[i], 1000.*(tip-large["pinch"][i, -1]))
        np.testing.assert_array_equal(grip[i], np.clip(g, 0., 1.))
    return dict(large, displacement=y, request=arm, finger=grip, flags=flags, crossing_job=ids)


def panel(large, small, extra):
    y = np.stack([large[:, 13:], extra[:, 1:13], extra[:, 13:], small[:, 7:19]], axis=1)
    return y.reshape(len(y), 4, 2, 6, 3)


def summary_rows(a):
    # Order the four cells full 12, full 6, small 12, small 6.
    p, q, r, s = a.T
    return np.column_stack([a, p-q, r-s, p-r, q-s, (p-q)-(r-s)])


def distance(x):
    return np.linalg.norm(x, axis=-1)


def effects(truth, y):
    if truth.shape[1:] != (4, 2, 6, 3) or y.shape != truth.shape:
        raise ValueError("Require 48 aligned outcomes at each decision")
    error = y-truth
    grip = distance(error[:, :, 1]-error[:, :, 0]).mean(-1)
    arm = distance(error[:, :, :, ::2]-error[:, :, :, 1::2]).mean((-2, -1))
    magnitude = distance(truth[:, :, 1]-truth[:, :, 0]).mean(-1)
    return np.column_stack([summary_rows(z) for z in (grip, arm, .5*(grip+arm), magnitude)])


def predictions(train, query, seeds=evaluation.SEEDS, trees=TREES):
    tx = mix.prepare(evaluation.visible(train, "spatial"))
    qx = mix.prepare(evaluation.visible(query, "spatial"))
    yield "gate", -1, qx.endpoints[:, :, 4]
    yield "fall", -1, qx.endpoints[:, :, 0]
    for seed in seeds:
        for design in ("native", "one"):
            r, a = rows_for(len(train["scene"]), design, seed)
            y = train["displacement"][r, a]
            w = learner.weights(train["task"], train["scene"], r)
            x = tx.take(r, a)
            for kind, view, label in (("gain", "geometry", "-gain"), ("gain", "video", "-gain-video"),
                                      ("residual", "geometry", "")):
                if design+label in LEARNERS:
                    pred = learner.run(x.features, qx.features, y, w, seed, kind, view, trees)
                    yield design+label, seed, pred
            if design == "one":
                for name, view in (("change", "relative"), ("change-geometry", "geometry")):
                    reg = mix.fit(x, y, w, seed, view, trees=trees)
                    yield name, seed, mix.expected(qx.endpoints, mix.estimates(reg, qx, view))


def read(root, phase, q, size):
    out = root/"feedback"
    originals = out/("small" if size == "small" else "")/phase
    reference = out/"hypotheses"/size/phase
    with np.load(originals/"estimates.npz", allow_pickle=False) as a, np.load(reference/"estimates.npz", allow_pickle=False) as b:
        for f in (a, b):
            np.testing.assert_array_equal(f["seeds"], evaluation.SEEDS)
            for key in ("task", "scene", "call", "cell", "body"):
                np.testing.assert_array_equal(f[key], q[key])
        preds = {}
        for k in LEARNERS:
            if k.startswith("change"):
                preds[k] = np.stack([mix.expected(b["endpoints"], w) for w in b["weight_"+k]])
            else:
                preds[k] = a["y_"+k]
        return preds


def run(root, phase):
    spec = plan(root)
    print("Protocol", spec, flush=True)
    if phase == "plan":
        return
    _, train, q = evaluation.data(root, phase)
    b = gentle_data.dataset(root, phase, q)
    extra = load(root, phase, q, b)
    print("Verified", len(q["task"]), "additional proposals", np.unique(extra["crossing_job"]), flush=True)
    actual = panel(q["displacement"], b["displacement"], extra["displacement"])
    large, small = read(root, phase, q, "large"), read(root, phase, q, "small")
    estimates, scores, counts = {}, {}, {}
    for k, seed, pred in predictions(train, extra):
        i = evaluation.SEEDS.index(seed) if seed != -1 else 0
        u, v = large[k][i], small[k][i]
        for seen in (u, v):
            np.testing.assert_allclose(pred[:, 0], seen[:, 0], atol=1.e-10, rtol=0.)
        full = panel(u, v, pred)
        out = effects(actual, full)
        scores.setdefault(k, []).append(out)
        estimates.setdefault(k, []).append(pred)
        row = {}
        for j, tag in enumerate(TREATMENTS):
            row[tag] = detection(actual[:, j, 1]-actual[:, j, 0], full[:, j, 1]-full[:, j, 0])
        counts.setdefault(k, []).append(row)
        if seed in (-1, evaluation.SEEDS[-1]):
            print(k, out[:, :4].mean(0).round(3), flush=True)
    dest = root/"feedback/isolate"/phase
    dest.mkdir(exist_ok=True)
    packed = {k: np.stack(v) for k, v in scores.items()}
    stats = evaluation.summarize(q, packed, PAIRS, NAMES)
    np.savez_compressed(dest/"estimates.npz", spec=spec, names=NAMES, conditions=TREATMENTS, measured=actual,
                        **{k: extra[k] for k in ("task", "scene", "call", "cell", "body", "flags", "crossing_job")},
                        **{"y_"+k: np.stack(v) for k, v in estimates.items()},
                        **{"score_"+k: v for k, v in packed.items()})
    for key, data in (("statistics", stats), ("detection", counts)):
        (dest/(key+".json")).write_text(json.dumps(data, indent=1, allow_nan=False)+"\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("phase", choices=("plan", "pilot", "source", "held"))
    args = ap.parse_args()
    run(args.root, args.phase)
