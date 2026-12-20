"""Does the first reading help when the controller chooses both experiments?

Select an initial command by expected reduction in prediction error on the
24 alternatives. Contrast a second test chosen after observing the first with
pairs planned entirely in advance, a fixed pair, and opening then closing.
Always restore the simulator between movements. Each plan receives just the
outcomes of its own experiments. The seven goals remain hidden until scoring.
"""
from __future__ import annotations

from itertools import combinations
import argparse
import json
from pathlib import Path

import numpy as np

import response_data as d
import response_memory as m
import response_score as stat
import response_vision as view
import response_one as single

PAIRS = tuple(combinations(range(d.Q), 2))
LOOKUP = np.full((d.Q, d.Q), -1)
for number, (a, b) in enumerate(PAIRS):
    LOOKUP[a, b] = LOOKUP[b, a] = number
OPEN_CLOSE = int(LOOKUP[d.LABELS.index("open"), d.LABELS.index("closed")])
COMPARE = ("first", "original", "random", "fixed", "open_close", "precommit", "joint", "expected",
           "original_adaptive", "original_expected")


def identical(p, j, k):
    return (np.all(p["grip"][:, j] == p["grip"][:, k], axis=1) &
            np.all(p["request"][:, j] == p["request"][:, k], axis=(1, 2)))


def planner(mem, p, posterior):
    """Choose one additional probe from the current distribution."""
    current = m.Memory(posterior, mem.sensory, mem.forecast, mem.indices)
    return single.selectors(current, p)[1]["expected_reduction"]


def pair_risks(mem, p):
    """Imagine each possible pair of measurements from the same prior case.

    Score the forecast error on all 18 contrasts using that case's other
    responses as hypothetical labels. Test data never enter this calculation.
    """
    w, z = mem.weight, mem.sensory
    obs = [m.evidence(z[:, :, None, j], z[:, None, :, j]) for j in range(d.Q)]
    objective, valid = [], []
    for j, k in PAIRS:
        post = m.normalize(w[:, None, :]*obs[j]*obs[k])
        risk = single.structure(mem.forecast-m.means(mem, post))
        objective.append((w*risk).sum(1))
        valid.append(~identical(p, j, k))
    ok = np.column_stack(valid)
    assert ok.any(1).all()
    return np.where(ok, np.column_stack(objective), np.inf), ok


def design(mem, p, read, visible, update):
    """The adaptive sequence reads only the first selected action before planning."""
    first = planner(mem, p, mem.weight).argmax(1)
    risks, allowed = pair_risks(mem, p)
    grid = np.array(PAIRS)
    joint = risks.argmin(1)
    rows = np.arange(len(first))
    def choose(initial):
        others = np.arange(d.Q)[None]
        pairs = LOOKUP[initial[:, None], others]
        ok = (pairs >= 0) & allowed[rows[:, None], pairs]
        assert ok.any(1).all()
        admissible = np.any(initial[:, None, None] == grid[None], axis=-1)
        precommit = np.where(admissible, risks, np.inf).argmin(1)
        mean = np.einsum("bk,bks->bs", mem.weight, mem.sensory[rows, :, initial])
        imagined = update(mem.weight, initial, (mean, visible))
        def pick(w):
            z = planner(mem, p, w)
            chosen = np.where(ok, z, -np.inf).argmax(1)
            return LOOKUP[initial, chosen]
        expected = pick(imagined)
        observed = update(mem.weight, initial, read(initial))
        active = pick(observed)
        for t in (active, expected, precommit):
            assert allowed[rows, t].all() and np.all(t >= 0)
        return dict(adaptive=active, expected=expected, precommit=precommit)
    decisions = choose(first)
    original = choose(np.zeros_like(first))
    decisions.update(joint=joint, original_adaptive=original["adaptive"], original_expected=original["expected"])
    return first, decisions


def observations(mem, p, read, update):
    """Tabulate one posterior for each pair before scoring its predicted decisions."""
    ids = [np.full(len(mem.weight), j) for j in range(d.Q)]
    values = [read(i) for i in ids]
    one = [update(mem.weight, i, result) for i, result in zip(ids, values, strict=True)]
    table = []
    for j, k in PAIRS:
        w = update(one[j], ids[k], values[k])
        other = update(one[k], ids[j], values[j])
        np.testing.assert_allclose(w, other, rtol=1.e-9, atol=1.e-12)
        table.append(np.where(identical(p, j, k)[:, None], one[j], w))
    return np.stack(one, axis=1), np.stack(table, axis=1)


def study(train, q, distance, sensor, camera):
    p = m.inputs(q)
    if sensor == "camera":
        initial = camera["initially"]
        mem, projection = view.camera_prior(train, p, distance, sensor, view.WIDTH, initial)
        def read(j):
            return view.response(q, camera, projection, j, view.WIDTH, sensor)
        def update(prior, j, reading):
            return view.revise(mem, prior, j, reading)
    else:
        initial = np.ones(len(distance), bool)
        mem = m.committee(train, p, distance, sensor)
        def read(j):
            return m.reading(q, j, sensor), initial
        def update(prior, j, reading):
            return m.update(mem, prior, j, reading[0])
    first, decisions = design(mem, p, read, initial, update)
    one, both = observations(mem, p, read, update)
    return mem, first, decisions, one, both


def evaluate(q, study_result, fixed=None):
    mem, first, picks, one, both = study_result
    truth = q["displacement"][:, d.Q:, -1]
    g = m.objectives(q)
    loss = m.distances_to_goal(truth[:, None], g)[:, 0]
    w = np.concatenate([one, both], axis=1)
    result, preferences = stat.assess(truth, loss, m.means(mem, w), m.expected_errors(mem, w, g))
    pair_scores = result[:, d.Q:]
    ix = np.arange(len(w))
    mix = stat.stable_mix(q["task"], q["scene"], len(w))
    if fixed is None:
        fixed = int(stat.weighted(pair_scores[:, :, stat.MEASURES.index("effect")], mix).argmin())
    methods = dict(first=result[ix, first], original=result[:, 0], random=pair_scores.mean(1),
                   fixed=pair_scores[:, fixed], open_close=pair_scores[:, OPEN_CLOSE])
    for label, value in picks.items():
        methods[label] = pair_scores[ix, value]
    means = {k: dict(zip(stat.MEASURES, stat.weighted(z, mix).tolist())) for k, z in methods.items()}
    compare = {}
    for alt in COMPARE:
        for name in single.LEVELS:
            j = stat.MEASURES.index(name)
            compare[name+"/"+alt] = methods[alt][:, j]-methods["adaptive"][:, j]
    for label in ("expected", "precommit", "joint", "adaptive"):
        compare["choice/"+label] = (picks[label] != picks["adaptive"]).astype(float)
    keep = {k: q[k] for k in ("task", "scene", "call", "cell")}
    counts = {k: np.bincount(a, minlength=len(PAIRS)).tolist() for k, a in picks.items()}
    counts["first"] = np.bincount(first, minlength=d.Q).tolist()
    data = dict(ids=np.array(PAIRS), first=first, **picks, **keep, values=result, decisions=preferences)
    return dict(n=len(w), means=means, fixed=fixed, counts=counts, paired=stat.describe(q, compare)), data


def plan(root, out, sensor, fixed):
    codes = ["response_data.py", "response_memory.py", "response_score.py", "response_information.py",
             "response_pixels.py", "response_vision.py", "response_one.py", "response_pairs.py"]
    spec = dict(base=d.sha(root/"response-locked"/"plan.json"), code={k: d.sha(Path(__file__).with_name(k))
               for k in codes}, sensor=sensor, fixed=fixed, pairs=PAIRS, compare=COMPARE,
               primary="After an informative first experiment, does the outcome help choose the second?",
               test="Contrast the adaptive policy with the same first action and precommitted second.",
               joint="Optimize the expected contrast error over all fifteen pairs before observations.",
               control="Apply both observed readings for the final forecast under every pair.",
               repeat="Use a single reading if both requested movements are identical.")
    out.mkdir(parents=True, exist_ok=True)
    path = out/("plan-"+sensor+".json")
    txt = json.dumps(spec, sort_keys=True, indent=2)+"\n"
    if not path.exists():
        path.write_text(txt)
    if path.read_text() != txt:
        raise ValueError("Changed two-experiment design")
    return d.sha(path)


def fit(root, train, q, sensors, choices=None):
    dist = m.distances(m.inputs(q), m.inputs(train))
    camera = view.load(root/"rgb-measure", q) if "camera" in sensors else None
    out = {}
    for kind in sensors:
        out[kind] = {}
        for view_name, distances in dist.items():
            result = study(train, q, distances, kind, camera)
            fixed = None if choices is None else choices[kind][view_name]
            out[kind][view_name] = evaluate(q, result, fixed)
    return out


def run(root, out, phase, camera):
    full = d.stack(d.archive_trials(root))
    train = d.subset(full, full["split"] == "train")
    pilot = d.subset(full, full["split"] == "pilot")
    sensors = ("camera",) if camera else m.SENSE
    development = fit(root, train, pilot, sensors)
    choices, code = {}, {}
    for sensor, rows in development.items():
        choices[sensor] = {v: report["fixed"] for v, (report, _) in rows.items()}
        code[sensor] = plan(root, out, sensor, choices[sensor])
        print(sensor, code[sensor], choices[sensor], flush=True)
    if phase == "pilot":
        items = development
    else:
        if phase == "source":
            q = d.subset(full, full["split"] == "eval")
        else:
            saved = d.stack(d.new_trials(root, root/"response-locked"/"contacts"))
            q = d.subset(saved, saved["split"] == "held")
        assert len(q["task"]) == {"source": 252, "held": 384}[phase]
        items = fit(root, train, q, sensors, choices)
    dest = out/phase
    dest.mkdir(exist_ok=True, parents=True)
    for sensor, rows in items.items():
        res = dict(phase=phase, sensor=sensor, protocol=code[sensor])
        for key, (summary, detail) in rows.items():
            with np.load(root/"response-one"/phase/(sensor+"-"+key+".npz")) as f:
                np.testing.assert_array_equal(detail["first"], f["effects"])
                np.testing.assert_allclose(detail["values"][:, :d.Q], f["values"][:, 1:], atol=1.e-8)
            np.savez_compressed(dest/(sensor+"-"+key+".npz"), **detail)
            res[key] = summary
            print(key, sensor, "errors", [round(summary["means"][label]["effect"], 3)
                  for label in ("first", "fixed", "open_close", "precommit", "joint", "expected", "adaptive")])
        (dest/(sensor+".json")).write_text(json.dumps(res, indent=1, allow_nan=False)+"\n")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("root", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("phase", choices=("pilot", "source", "held"))
    a.add_argument("--camera", action="store_true")
    opts = a.parse_args()
    run(opts.root, opts.out, opts.phase, opts.camera)
