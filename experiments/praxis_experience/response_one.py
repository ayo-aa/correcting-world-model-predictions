"""Compare one diagnostic movement with one ordinary movement.

Choose the experiment before any new observation. The main rule minimizes
the expected error on action differences. Historical simulator responses
supply possible readings and corresponding labels for the alternatives. Each
historical example can generate both the reading and labels for a hypothetical
world. The actual labels enter only the evaluator. Goals arrive after selection.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import response_data as d
import response_memory as m
import response_score as stat
import response_vision as vision
from response_information import prior_policy

POLICIES = ("effects", "endpoint", "spread", "opposite", "expected")
COMPARE = ("original", "fixed", "before", "random", "endpoint", "spread", "opposite", "expected")
LEVELS = ("position", "effect", "decision")
MAIN = "effects"


def structure(x):
    arm, grip = stat.outcomes(x)
    return .5*(np.linalg.norm(arm, axis=-1).mean(axis=(-1, -2))+np.linalg.norm(grip, axis=-1).mean(-1))


def selectors(mem, p):
    w, observations, y = mem.weight, mem.sensory, mem.forecast
    estimate = m.means(mem, w)
    origin = (w*structure(y-estimate[:, None])).sum(axis=1)
    loss, change, spread = [], [], []
    for j in range(d.Q):
        z = observations[:, :, j]
        post = m.normalize(w[:, None, :]*m.evidence(z[:, :, None], z[:, None, :]))
        predictions = m.means(mem, post)
        error = structure(y-predictions)
        loss.append((w*error).sum(-1))
        change.append((w*np.square(predictions-estimate[:, None]).sum(-1).mean(-1)).sum(-1))
        center = (w[:, :, None]*z).sum(1)
        spread.append((w[:, :, None]*np.square(z-center[:, None])).sum(axis=(1, 2)))
    gain = origin[:, None]-np.column_stack(loss)
    inc = np.column_stack(change)
    var = np.column_stack(spread)
    # Choose one of six actions. The probe may be the original command.
    contrast = np.where(p["grip"][:, 0].mean(1) >= .5, d.LABELS.index("open"), d.LABELS.index("closed"))
    plan = dict(effects=gain.argmax(1), endpoint=inc.argmax(1), spread=var.argmax(1), opposite=contrast,
                expected=prior_policy(mem, p)["expected"])
    assert tuple(plan) == POLICIES
    return plan, dict(expected_reduction=gain, expected_shift=inc, uncertainty=var)


def infer(train, q, distance, sensor, cam):
    p = m.inputs(q)
    if sensor == "camera":
        mem, projection = vision.camera_prior(train, p, distance, sensor, vision.WIDTH, cam["initially"])
        def observe(a):
            val = vision.response(q, cam, projection, a, vision.WIDTH, sensor)
            return vision.revise(mem, mem.weight, a, val)
    else:
        mem = m.committee(train, p, distance, sensor)
        def observe(a):
            return m.update(mem, mem.weight, a, m.reading(q, a, sensor))
    plan, signals = selectors(mem, p)
    # Open the observation for each possible one-trial policy separately.
    post = np.stack([observe(np.full(len(distance), i)) for i in range(d.Q)], axis=1)
    return mem, plan, signals, post


def evaluate(q, result, fixed=None):
    mem, plan, signals, w = result
    weights = stat.stable_mix(q["task"], q["scene"], len(w))
    goal = m.objectives(q)
    truth = q["displacement"][:, d.Q:, -1]
    cost = m.distances_to_goal(truth[:, None], goal)[:, 0]
    params = np.concatenate([mem.weight[:, None], w], axis=1)
    values, chosen = stat.assess(truth, cost, m.means(mem, params), m.expected_errors(mem, params, goal))
    x = values[:, 1:]
    if fixed is None:
        fixed = int(stat.weighted(x[:, :, stat.MEASURES.index("effect")], weights).argmin())
    h = np.arange(len(x))
    scores = {"before": values[:, 0], "random": x.mean(1), "fixed": x[:, fixed]}
    scores.update({key: x[:, i] for i, key in enumerate(d.LABELS)})
    scores.update({key: x[h, a] for key, a in plan.items()})
    info = {k: dict(zip(stat.MEASURES, stat.weighted(s, weights).tolist())) for k, s in scores.items()}
    changes = {}
    for alt in COMPARE:
        for key in LEVELS:
            gap = scores[alt]-scores[MAIN]
            changes[key+"/"+alt] = gap[:, stat.MEASURES.index(key)]
    comparisons = stat.describe(q, changes)
    hist = {k: np.bincount(a, minlength=d.Q).tolist() for k, a in plan.items()}
    summary = dict(n=len(w), fixed=fixed, scores=info, paired=comparisons, histogram=hist)
    keep = {k: q[k] for k in ("task", "scene", "call", "cell")}
    summary["mean_estimated_reduction"] = float(weights@signals["expected_reduction"].max(1))
    summary["minimum_actual_error"] = float(weights@x[:, :, stat.MEASURES.index("effect")].min(1))
    return summary, dict(**plan, **signals, **keep, values=values, decisions=chosen)


def design(root, out, sensor, fixed):
    out.mkdir(parents=True, exist_ok=True)
    codes = ("response_value.py", "response_information.py", "response_vision.py", "response_one.py",
             "response_memory.py", "response_data.py", "response_score.py", "response_pixels.py")
    spec = dict(base=d.sha(root/"response-locked"/"plan.json"), sensor=sensor, choices=d.LABELS,
                main=MAIN, policies=POLICIES, controls=COMPARE, fixed=fixed,
                visibility="All decisions precede measurements and goal release.",
                acquisition="Minimize expected norm of arm and gripper contrast errors.",
                feedback="Reweight retrieved memories with the measured response to one movement.",
                code={k: d.sha(Path(__file__).with_name(k)) for k in codes})
    txt = json.dumps(spec, sort_keys=True, indent=2)+"\n"
    path = out/("one-"+sensor+".json")
    if not path.exists():
        path.write_text(txt)
    if path.read_text() != txt:
        raise ValueError("Changed single-probe protocol")
    return d.sha(path)


def fit(root, train, q, sensor_list, saved=None):
    distances = m.distances(m.inputs(q), m.inputs(train))
    camera = vision.load(root/"rgb-measure", q) if "camera" in sensor_list else None
    out = {}
    for kind in sensor_list:
        out[kind] = {}
        for k, dist in distances.items():
            fixed = None if saved is None else saved[kind][k]
            result = infer(train, q, dist, kind, camera)
            out[kind][k] = evaluate(q, result, fixed)
    return out


def run(root, out, phase, camera):
    full = d.stack(d.archive_trials(root))
    train = d.subset(full, full["split"] == "train")
    pilot = d.subset(full, full["split"] == "pilot")
    sensors = ("camera",) if camera else m.SENSE
    development = fit(root, train, pilot, sensors)
    selected, code = {}, {}
    for sensor, row in development.items():
        selected[sensor] = {k: report["fixed"] for k, (report, _) in row.items()}
        code[sensor] = design(root, out, sensor, selected[sensor])
        print(sensor, code[sensor], selected[sensor], flush=True)
    if phase == "pilot":
        panel, items = pilot, development
    else:
        if phase == "source":
            panel = d.subset(full, full["split"] == "eval")
        else:
            cross = d.stack(d.new_trials(root, root/"response-locked"/"contacts"))
            panel = d.subset(cross, cross["split"] == "held")
        assert len(panel["task"]) == {"source": 252, "held": 384}[phase]
        items = fit(root, train, panel, sensors, selected)
    dest = out/phase
    dest.mkdir(exist_ok=True, parents=True)
    for sensor, data in items.items():
        res = dict(phase=phase, protocol=code[sensor], sensor=sensor)
        for k, (summary, detail) in data.items():
            if phase != "pilot":
                with np.load(root/"response-value"/phase/(sensor+"-"+k+".npz")) as ref:
                    np.testing.assert_array_equal(detail["expected"], ref["probe"])
                    for name, key in (("second", "expected"), ("neither", "before"), ("first", "original")):
                        expected = ref["scores"][:, list(ref["names"]).index(name)]
                        match = stat.stable_mix(panel["task"], panel["scene"], len(expected))
                        np.testing.assert_allclose(stat.weighted(expected, match),
                            [summary["scores"][key][j] for j in stat.MEASURES], rtol=0., atol=1.e-8)
            res[k] = summary
            np.savez_compressed(dest/(sensor+"-"+k+".npz"), **detail)
            print(k, sensor, "forecast error", [round(summary["scores"][i]["effect"], 3)
                  for i in ("original", "fixed", "opposite", "expected", "endpoint", "effects")])
        (dest/(sensor+".json")).write_text(json.dumps(res, indent=1, allow_nan=False)+"\n")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("root", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("phase", choices=("pilot", "source", "held"))
    a.add_argument("--camera", action="store_true")
    opt = a.parse_args()
    run(opt.root, opt.out, opt.phase, opt.camera)
