"""Can past camera experience identify harmful changes to a Praxis proposal?

Compare shared and independent rule assignments while holding action forecasts
fixed. The first outcome measures probability accuracy. The second measures
the cost of acting on a probability. Both use matched simulator branches.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import json
import numpy as np

from continuation_sanity import targets
import gentle_data
from inquiry_mix import crossed_interval
from motion_evaluation import data, visible
import paired_risk as risk
from partial_execution import sha
from recorded_motion import preparation
from response_memory import distances_to_goal
from response_score import grouped
import spectrum_inquiry as iq
import spectrum_score as study

TRAINING = ("mix", "video", "native")
FIXED = ("anchor", "uniform", "fall", "gate")
COMPARISONS = (("independent", "shared"), ("margin", "shared"), ("best", "shared"),
               ("veto_independent", "veto_shared"))
CODES = ("paired_risk.py", "paired_score.py")


def plan(root):
    out = root/"feedback/risk"
    out.mkdir(parents=True, exist_ok=True)
    info = dict(acquisition=study.plan(root), code={k: sha(Path(__file__).with_name(k)) for k in CODES},
                training=TRAINING, controls=FIXED, seeds=study.SEEDS, trees=risk.TREES,
                rules=risk.RULES, scale=risk.SIGMA, prior=risk.prior(1).tolist(),
                hypothesis="Within a state, the same grasp rule links what would happen under two movements.",
                design="Fix every marginal. Compare joint beliefs based on shared or independent rules.",
                exposure="One visible outcome per training state, measured with the two cameras.",
                model="Learn one distribution over rules per state. Exclude goal, task and video from predictor.",
                primary="Mean squared probability error across 22 alternatives, shared vs independent, mix at 64.",
                secondary="Score the single best alternative, including when the original is preferred.",
                behavioral="Rank all feasible actions by posterior expected distance. Also veto the best change.",
                loss="Extra distance in mm from best available movement. Record harm and benefit rates.",
                tolerance=risk.TOLERANCE, threshold=risk.LIMIT, margin=risk.MARGIN,
                goals="Primary uses original local goals. A supplementary test uses six fixed 30 mm displacements.",
                sample="Sixteen source evaluation episodes for development. Sixteen further tasks for validation.",
                limits="The rules approximate state uncertainty. One selected action cannot identify the true coupling.")
    msg = json.dumps(info, indent=2, sort_keys=True)+"\n"
    file = out/"protocol.json"
    if not file.exists():
        file.write_text(msg)
    if file.read_text() != msg:
        raise ValueError("The declared experiment changed")
    return sha(file)


def fits(b, z, plans, query, seeds=study.SEEDS):
    x = visible(b, "spatial")
    feature, test = iq.context(x, False), iq.context(query, False)
    possible = risk.mechanisms(x)
    n = len(test)
    for k in FIXED:
        if k in ("anchor", "uniform"):
            p = risk.prior(n, k == "anchor")
        else:
            p = np.zeros((n, len(risk.RULES)))
            p[:, risk.RULES.index(k)] = 1.
        yield k, -1, p, 0
    for j, seed in enumerate(seeds):
        for k in TRAINING:
            p, rows = risk.learn(b, z, plans[k][j], feature, possible, test, seed)
            yield k, seed, p, len(rows)


def contrasts(row):
    out = {}
    for v in ("brier", "selected", "risk", "selected_risk"):
        out[v+"_diff"] = row[v+"_independent"]-row[v+"_shared"]
    for a, b in COMPARISONS:
        for key in risk.METRICS:
            out[a+"__minus__"+b+"_"+key] = row[a+"_"+key]-row[b+"_"+key]
    return out


def summarize(test, values):
    """Equal weight per episode within tasks. Resample groups and training orders."""
    groups = {}
    for key, record in values.items():
        stacked = np.stack(record, axis=1)
        units, summary = grouped(test, stacked.reshape(len(stacked), -1))
        groups[key] = summary.reshape(len(units), *stacked.shape[1:]).transpose(1, 0, 2)
    for a, b in (("anchor", "mix"), ("native", "mix"), ("mix", "video"),
                 ("fall", "mix"), ("gate", "mix")):
        groups[a+"__minus__"+b] = groups[a]-groups[b]
    return groups, units


def run(root, phase, size):
    spec = plan(root)
    print("Protocol", spec, flush=True)
    if phase == "plan":
        return
    if phase == "held" and size != 64:
        raise ValueError("Use every training episode for task transfer")
    b, z = study.training(root, size)
    assigned, tag = study.archive(root, size, b, z, study.plan(root))
    _, _, q = data(root, phase)
    test = gentle_data.dataset(root, phase, q)
    if not set(test["scene"]).isdisjoint(b["scene"]):
        raise ValueError("Training and evaluation overlap")
    x = visible(test, "spatial")
    paths = risk.mechanisms(x)
    samples, accepted = {}, {}
    for method, seed, p, n in fits(b, z, assigned, x):
        samples.setdefault(method, []).append(p)
        accepted.setdefault(method, []).append(n)
    out = root/"feedback/risk"/f"n{size}"/phase
    out.mkdir(exist_ok=True, parents=True)
    meta = {k: test[k] for k in ("task", "scene", "call", "cell", "body")}
    np.savez_compressed(out/"beliefs.npz", spec=spec, design=tag, seeds=study.SEEDS,
                        **{k: np.stack(p) for k, p in samples.items()}, **meta)
    for goal_type, goal in targets(preparation(test)).items():
        forecast = risk.Forecast.build(paths, goal)
        actual = distances_to_goal(test["displacement"][:, None], goal)[:, 0]
        values = {}
        for key, beliefs in samples.items():
            for p in beliefs:
                f = forecast.price(p)
                fields = risk.evaluate(f, actual)
                fields.update(contrasts(fields))
                names = tuple(fields)
                values.setdefault(key, []).append(np.column_stack(tuple(fields.values())))
        aggregate, units = summarize(test, values)
        stats = {}
        for key, matrix in aggregate.items():
            ci = crossed_interval(matrix)
            stats[key] = {k: dict(mean=float(v), interval=r.tolist())
                          for k, v, r in zip(names, matrix.mean((0, 1)), ci, strict=True)}
        (out/(goal_type+".json")).write_text(json.dumps(dict(stats=stats, accepted=accepted),
            indent=1, allow_nan=False)+"\n")
        np.savez_compressed(out/(goal_type+".npz"), spec=spec, design=tag, groups=units, names=names,
                            **{k: np.stack(v) for k, v in values.items()}, **meta)
        print(goal_type, stats["mix"]["brier_diff"], stats["mix"]["independent__minus__shared_distance"],
              flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("phase", choices=("plan", "pilot", "source", "held"))
    ap.add_argument("--size", type=int, default=64, choices=study.SIZES)
    a = ap.parse_args()
    run(a.root, a.phase, a.size)
