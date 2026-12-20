"""Test single-exposure learning using measured feedback and matched controls."""
from __future__ import annotations

import argparse
from pathlib import Path
import json

import numpy as np

from continuation_learning import rows_for
import gentle_data
import gentle_score
from hypothesis_score import targets, preparation, assess
import measured_feedback as capture
from measured_training import partial, candidates, predictions
from motion_evaluation import data, summarize, SEEDS, ORIGINS, LABELS
from motion_sensitivity import protocol, detection, vector
from partial_execution import sha
from response_data import subset

VARIANTS = (("gain", "gain", "geometry", False), ("gain-exact", "gain", "geometry", True),
            ("gain-video", "gain", "video", False),
            ("offset", "residual", "geometry", False), ("offset-exact", "residual", "geometry", True),
            ("mix", "mix", "geometry", False), ("mix-exact", "mix", "geometry", True),
            ("mix-video", "mix", "video", False))
PAIRS = tuple((a+"-"+j, a+"-"+j+"-exact") for a in ("native", "one") for j in ("gain", "offset", "mix"))
PAIRS += tuple(("native-"+j, "one-"+j) for j in ("gain", "offset", "mix", "gain-video", "mix-video"))
PAIRS += tuple((s, "one-"+j) for s in ("gate", "fall") for j in ("gain", "offset", "mix"))
PAIRS += tuple((a+"-"+j, a+"-"+j+"-video") for a in ("native", "one") for j in ("gain", "mix"))
PAIRS += (("one-gain", "one-mix"), ("one-offset", "one-mix"), ("native-offset", "native-mix"))
FILES = ("measured_score.py", "measured_training.py", "measured_feedback.py")


def plan(root):
    folder = root/"feedback/camera"
    spec = dict(base=protocol(root), code={k: sha(Path(__file__).with_name(k)) for k in FILES},
                sensors=capture.protocol(folder)[0], seeds=SEEDS, variants=VARIANTS, pairs=PAIRS,
                input="Only measured hand state, selected camera observations and candidate commands enter the model.",
                training="One native or one random outcome. Filter invalid camera measurements after selecting the movement.",
                exact="Use the true displacement only at the same selected and measured outcomes.",
                main="Does diverse experience improve a gain-and-offset predictor using measured labels?",
                alternatives="Offset from a physical rule and conditional weights on physical predictions.",
                validation="Stratify by command range. Larger interventions are primary.",
                preliminary="Only the first 16 insertion training layouts. Evaluate on the eight stacking layouts.",
                prospective="Repeat with all 64 training episodes. Test both task directions and the 16 outside tasks.")
    p = folder/"training.json"
    text = json.dumps(spec, indent=2, sort_keys=True)+"\n"
    if not p.exists():
        p.write_text(text)
    if text != p.read_text():
        raise ValueError("Changed measurement comparison")
    return sha(p)


def source(root, phase, train):
    if phase == "first":
        a, z = capture.gather(root, root/"feedback/camera", False)
        mask = partial(a)
        result = subset(a, mask)
        ref = subset(train, partial(train))
        for k in ref:
            np.testing.assert_array_equal(result[k], ref[k])
        return result, subset(z, mask)
    return train, capture.read(root, train)


def simulate(train, camera, tests, seeds=SEEDS, variants=VARIANTS):
    assert set(train["split"]) == {"train"}
    for q in tests.values():
        assert set(train["scene"]).isdisjoint(set(q["scene"]))
    inputs = candidates(train)
    menus = {k: candidates(q) for k, q in tests.items()}
    for label, i in [("gate", 4), ("fall", 0)]:
        yield label, -1, np.array([], int), np.array([], int), {k: m.endpoints[:, :, i] for k, m in menus.items()}
    for seed in seeds:
        for strategy in ("native", "one"):
            _, act = rows_for(len(train["scene"]), strategy, seed)
            for name, picked, y in predictions(train, camera, act, inputs, menus, seed, variants):
                yield strategy+"-"+name, seed, act, picked, y


def report(root, phase, train, records, tests, spec):
    dest = root/"feedback/camera"/phase
    dest.mkdir(parents=True, exist_ok=True)
    goals = {k: targets(preparation(q)) for k, q in tests.items()}
    scores = {k: {} for k in tests}
    forecasts = {k: {} for k in tests}
    actions = {}
    count = {}
    for name, seed, act, accepted, outputs in simulate(train, records, tests):
        if seed != -1:
            key = f"{name.split('-')[0]}_{seed}"
            an = np.column_stack((act, np.isin(np.arange(len(act)), accepted)))
            np.testing.assert_array_equal(actions.setdefault(key, an), an)
            count[key] = len(accepted)
        for k, pred in outputs.items():
            cost = assess(tests[k], pred, goals[k])
            scores[k].setdefault(name, []).append(cost)
            forecasts[k].setdefault(name, []).append(pred)
    print(phase, "accepted", count, flush=True)
    np.savez_compressed(dest/"exposures.npz", spec=spec, seeds=SEEDS, **actions,
                        **{k: train[k] for k in ("task", "scene", "call")})
    for k, q in tests.items():
        path = dest/k
        path.mkdir(exist_ok=True)
        entries = {s: np.stack(rows) for s, rows in scores[k].items()}
        labels = LABELS if k == "large" else gentle_score.NAMES
        columns = ("effect", "arm", "grip", "decision", "keep", "carry", "original")
        columns += ("other_choice",) if k == "large" else ("other_decision", "timing", "worse", "cautious")
        stats = summarize(q, entries, PAIRS, labels, columns)
        np.savez_compressed(path/"estimates.npz", metrics=labels, spec=spec, seeds=SEEDS,
                            **{s: q[s] for s in ("task", "scene", "call", "cell", "body")},
                            **{"score_"+s: v for s, v in entries.items()},
                            **{"y_"+s: np.stack(v) for s, v in forecasts[k].items()})
        detected = {s: [detection(vector(q["displacement"]), vector(v)) for v in a]
                    for s, a in forecasts[k].items()}
        (path/"sensitivity.json").write_text(json.dumps(detected, indent=1, allow_nan=False)+"\n")
        (path/"statistics.json").write_text(json.dumps(stats, indent=1, allow_nan=False)+"\n")
        print(k, [(s, round(stats["effect"][s]["mean"], 3)) for s in ("fall", "native-gain", "one-gain", "one-mix")])


def main(root, phase):
    spec = plan(root)
    print("Training specification", spec, flush=True)
    if phase == "plan":
        return
    _, t, q = data(root, phase)
    b, z = source(root, phase, t)
    use = "source" if phase in ("transfer", "first") else phase
    tests = dict(large=q, small=gentle_data.dataset(root, use, q))
    if phase in ("first", "transfer"):
        tasks = ORIGINS[1:] if phase == "first" else ORIGINS
        for task in tasks:
            j = b["task"] != task
            report(root, phase+"/"+task, subset(b, j), subset(z, j),
                   {k: subset(v, v["task"] == task) for k, v in tests.items()}, spec)
    else:
        report(root, phase, b, z, tests, spec)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("phase", choices=("plan", "pilot", "source", "first", "transfer", "held"))
    args = ap.parse_args()
    main(args.root, args.phase)
