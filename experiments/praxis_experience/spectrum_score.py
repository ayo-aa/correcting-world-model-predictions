"""Compare planned and incidental experience at a fixed observation count.

The selector can use past camera feedback. The prediction model receives
only the chosen camera labels and the current observations and commands.
Every assignment is frozen before scoring either action scale or any goal.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import gentle_data
import gentle_score
from hypothesis_score import targets, preparation, assess
import measured_score
from measured_training import candidates, predictions
from motion_evaluation import data, summarize, LABELS, visible
from motion_sensitivity import detection, vector
from partial_execution import sha
from response_data import subset
import spectrum_capture as capture
import spectrum_data as arc
import spectrum_inquiry as planner

SIZES = (16, 32, 64)
SEEDS = tuple(map(int, np.random.default_rng(7165).choice(np.arange(4000000, 9000000), 12, replace=False)))
MODELS = (("mix", "mix", "geometry", False), ("gain", "gain", "geometry", False))
COMPARISONS = (("mix", "video"), ("prior", "video"), ("uncertain", "video"), ("sense", "video"),
               ("shuffle", "video"), ("random", "video"), ("balanced", "video"),
               ("full", "video"), ("native", "video"), ("reverse", "video"), ("small", "video"),
               ("mix", "sense"), ("mix", "prior"), ("mix", "uncertain"),
               ("full", "small"), ("random", "mix"), ("native", "random"), ("full", "mix"))
BASELINES = ("gate", "fall", "ignore")
PAIRS = tuple((a+"-"+m, b+"-"+m) for m, *_ in MODELS for a, b in COMPARISONS)
PAIRS += tuple((a, b+"-"+m) for m, *_ in MODELS for a in BASELINES
               for b in ("video", "mix", "random", "sense", "full", "small"))
CODES = ("spectrum_score.py", "spectrum_capture.py", "spectrum_data.py", "spectrum_inquiry.py")


def plan(root):
    out = root/"feedback/spectrum"
    settings = dict(protocol=capture.plan(out)[0], base=measured_score.plan(root),
        code={k: sha(Path(__file__).with_name(k)) for k in CODES}, seeds=SEEDS,
        trials=planner.STRATEGIES, comparisons=PAIRS, targets=MODELS, sizes=SIZES,
        acquisition="One sensor reading from each independently supplied training state. No retries.",
        exposure="Each free action has the same arm path within a state. The future goals are unknown.",
        controls="Prescribe one full and one small change in each direction in every eight states.",
        schedule="Keep the other slots random, use uncertainty, or predict the reduction in contrast error.",
        information="The physical model uses one observed three-dimensional displacement per selected action.",
        sensor="Camera labels at the two endpoints. No exact displacements or simulator contact labels.",
        primary="At 64 episodes, compare video and matched random acquisition using fixed physical mixture features.",
        endpoints="Report signed grip-difference error at 6 mm with small grip changes and at 12 mm with full changes.",
        second="Report action selection loss and the number of detections and false alarms at 5 mm.",
        attribution="Use prior, uncertainty, camera-only and frequency-matched offline controls for the same predictor.",
        validation="Sixteen additional tasks, 384 proposals. Resample tasks and training runs independently.",
        source="The two source task evaluations are exploratory, including the 16 and 32 episode comparisons.",
        limit="Simulator state resets provide candidate outcomes offline. The next state follows the logged path.")
    text = json.dumps(settings, indent=2, sort_keys=True)+"\n"
    path = out/"comparison.json"
    if not path.exists():
        path.write_text(text)
    if path.read_text() != text:
        raise ValueError("Changed inquiry experiment")
    return sha(path)


def training(root, size):
    if size not in SIZES:
        raise ValueError("Unplanned training subset")
    if size == 64:
        return arc.read(root)
    b, z, _ = arc.gather(root, False)
    use = (b["scene"] >= 2100) & (b["scene"] < 2100+size//2)
    expected = {(t, k) for t in capture.TASKS for k in range(2100, 2100+size//2)}
    if set(zip(b["task"][use], b["scene"][use], strict=True)) != expected:
        raise ValueError("Training set is incomplete")
    return subset(b, use), subset(z, use)


def design(b, z, seeds=SEEDS):
    if set(b["split"]) != {"train"}:
        raise ValueError("Only training data can influence the choices")
    x = visible(b, "spatial")
    lib = planner.Library.create(x)
    choices = []
    for seed in seeds:
        a, prescribed, order = planner.experiment(lib, x, b["task"], b["scene"], z, seed)
        choices.append(dict(**a, prescribed=prescribed, order=order))
    frozen = {k: np.stack([q[k] for q in choices]) for k in choices[0]}
    return frozen


def archive(root, size, b, z, spec):
    path = root/"feedback/spectrum"/f"n{size}"
    path.mkdir(exist_ok=True)
    file = path/"experiments.npz"
    keys = ("task", "scene", "call")
    if not file.is_file():
        assignments = design(b, z)
        with file.open("xb") as f:
            np.savez_compressed(f, spec=spec, seeds=SEEDS, **assignments, **{k: b[k] for k in keys})
    with np.load(file, allow_pickle=False) as f:
        assert str(f["spec"]) == spec
        np.testing.assert_array_equal(f["seeds"], SEEDS)
        for k in keys:
            np.testing.assert_array_equal(f[k], b[k])
        plans = {k: f[k] for k in ("order", "prescribed")+planner.STRATEGIES}
    return plans, sha(file)

def forecast(train, camera, plans, tests, seeds=SEEDS, trees=96):
    model_inputs = candidates(train)
    menus = {k: candidates(q) for k, q in tests.items()}
    for m, i in (("gate", 4), ("fall", 0)):
        yield m, -1, 0, {k: t.endpoints[:, :, i] for k, t in menus.items()}
    # This comparator always prices the grip as if it followed the given sequence.
    ignore = {}
    for name, m in menus.items():
        idx = ([0]+list(range(1, 7))*4 if name == "large" else [0]+list(range(1, 7))*3+[0]*4)
        ignore[name] = m.endpoints[:, idx, 4]
        np.testing.assert_array_equal(vector(ignore[name]), 0.)
    yield "ignore", -1, 0, ignore
    for i, seed in enumerate(seeds):
        for policy in planner.STRATEGIES:
            choices = plans[policy][i]
            for spec, accepted, answers in predictions(train, camera, choices, model_inputs, menus, seed,
                                                       MODELS, trees=trees):
                yield policy+"-"+spec, seed, len(accepted), answers


def report(root, phase, size, spec):
    b, z = training(root, size)
    designs, tag = archive(root, size, b, z, spec)
    print("Assigned", len(b["scene"]), "interactions per fit", tag, flush=True)
    if phase == "assign":
        return
    if phase == "held" and size != 64:
        raise ValueError("Use the complete training sample for the independent task evaluation")
    dest = root/"feedback/spectrum"/f"n{size}"/phase
    dest.mkdir(parents=True, exist_ok=True)
    _, _, q = data(root, phase)
    assert set(q["scene"]).isdisjoint(b["scene"])
    tests = dict(large=q, small=gentle_data.dataset(root, phase, q))
    goals = {k: targets(preparation(v)) for k, v in tests.items()}
    score = {k: {} for k in tests}
    detect = {k: {} for k in tests}
    accepted = {}
    for name, seed, n, outputs in forecast(b, z, designs, tests):
        if seed != -1:
            accepted.setdefault(name, []).append(n)
        for k, pred in outputs.items():
            if not np.isfinite(pred).all():
                raise ValueError("Found an invalid forecast")
            obs = assess(tests[k], pred, goals[k])
            stats = detection(vector(tests[k]["displacement"]), vector(pred))
            score[k].setdefault(name, []).append(obs)
            detect[k].setdefault(name, []).append(stats)
        if name == "shuffle-gain":
            print("Training order", seed, flush=True)
    for k, q in tests.items():
        path = dest/k
        path.mkdir(exist_ok=True)
        values = {s: np.stack(v) for s, v in score[k].items()}
        labels = LABELS if k == "large" else gentle_score.NAMES
        columns = ("effect", "grip", "arm", "original", "keep", "carry", "decision")
        columns += ("other_choice",) if k == "large" else ("other_decision", "cautious", "better", "worse",
                                                            "cautious_worse", "cautious_better")
        stats = summarize(q, values, PAIRS, labels, columns)
        np.savez_compressed(path/"scores.npz", spec=spec, design=tag, seeds=SEEDS, labels=labels,
                            **{s: q[s] for s in ("task", "scene", "call", "cell", "body")},
                            **{"score_"+s: v for s, v in values.items()})
        for key, record in (("statistics", stats), ("observations", accepted), ("detection", detect[k])):
            (path/(key+".json")).write_text(json.dumps(record, indent=1, allow_nan=False)+"\n")
        print(k, [(s, round(stats["grip"][s]["mean"], 3)) for s in ("gate", "fall", "mix-mix", "video-mix")])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("phase", choices=("plan", "assign", "pilot", "source", "held"))
    ap.add_argument("--size", type=int, default=64, choices=SIZES)
    args = ap.parse_args()
    spec = plan(args.root)
    print("Protocol", spec, flush=True)
    if args.phase != "plan":
        report(args.root, args.phase, args.size, spec)
