"""Test the value of remembering observed pairs at matched observation counts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from continuation_sanity import targets
from continuation_score import goal_average
import error_memory as library
import gentle_data
from inquiry_mix import crossed_interval
import motion_evaluation as evaluation
from paired_score import plan as previous
from partial_execution import sha
from recorded_motion import preparation
from response_memory import distances_to_goal
from response_score import grouped
from spectrum_score import SEEDS, SIZES, training

DESIGNS = ("local", "wide", "arm")
DEFAULT = "local-paired"
TESTS = (("local-unpaired", DEFAULT), ("local-shuffled", DEFAULT), ("local-common", DEFAULT),
         ("shared", DEFAULT), ("independent", DEFAULT), ("fixed", DEFAULT), ("margin", DEFAULT),
         ("wide-paired", DEFAULT), ("arm-paired", DEFAULT), (DEFAULT, "exact-paired"),
         ("wide-unpaired", "wide-paired"), ("arm-unpaired", "arm-paired"))
CODE = ("error_score.py", "error_memory.py")


def plan(root):
    out = root/"feedback/errors"
    out.mkdir(exist_ok=True, parents=True)
    info = dict(code={k: sha(Path(__file__).with_name(k)) for k in CODE}, earlier=previous(root),
        tests=TESTS, orders=SEEDS, sizes=SIZES, strategies=DESIGNS, nearest=library.K,
        base="Freeze the untrained anchored 13-rule distribution. Select its best nonoriginal action.",
        decision="Keep the original unless the replacement has positive expected gain and risk at most 0.1.",
        learning="One original and one changed camera measurement from the same or different states.",
        eligibility="Both sensor tracks must be usable. Retain the same rows for the exact comparison.",
        memories="Errors relative to a physical estimate that includes falling. No evaluation outcomes.",
        joint="Use the same 16 neighboring observations in coupled and crossed comparisons.",
        primary="Squared harm probability error for a fixed proposal. Compare paired with crossed local errors.",
        control="Compare paired with different-state observations at equal attempted interaction count.",
        decision_metrics="Extra distance, harm, benefit and intervention rates. Also require 2 mm expected gain.",
        goals="Prescribed local tasks and six independent, fixed directions. No goals before testing.",
        test="Use all 64 episodes to predict decisions from 16 other tasks. Source comparisons are exploratory.",
        caveat="Training pairs require the simulator to reset. A paired forecast uses two separate measurements.")
    msg = json.dumps(info, indent=2, sort_keys=True)+"\n"
    p = out/"protocol.json"
    if not p.exists():
        p.write_text(msg)
    if p.read_text() != msg:
        raise ValueError("Changed memory protocol")
    return sha(p)


def predictions(data, camera, q, seeds=SEEDS):
    if set(data["split"]) != {"train"}:
        raise ValueError("Use training episodes only")
    x = library.Inputs.build(evaluation.visible(data, "spatial"))
    zeros = np.zeros_like(q.improvement)
    for key, score in dict(fixed=zeros, margin=(q.improvement <= library.MARGIN).astype(float),
                           shared=q.shared, independent=q.independent).items():
        yield key, -1, score, 0
    for seed in seeds:
        for design in DESIGNS:
            a = library.changes(len(data["scene"]), design, seed)
            for same in (True, False):
                p, kept = library.recall(x, camera, a, q, seed, same)
                for method, forecast in p.items():
                    yield design+"-"+method, seed, forecast, kept
            if design == "local":
                clean = dict(ok=camera["ok"], motion=data["displacement"])
                p, kept = library.recall(x, clean, a, q, seed, True)
                yield "exact-paired", seed, p["paired"], kept


def summarize(q, table, fields):
    values, stats = {}, {}
    for name, a in table.items():
        n, groups, d = a.shape
        u, b = grouped(q, a.transpose(1, 0, 2).reshape(groups, -1))
        values[name] = b.reshape(len(u), n, d).transpose(1, 0, 2)
    for a, b in TESTS:
        values[a+"__minus__"+b] = values[a]-values[b]
    for k, v in values.items():
        stats[k] = {key: dict(mean=float(a), interval=ci.tolist())
                    for key, a, ci in zip(fields, v.mean((0, 1)), crossed_interval(v), strict=True)}
    return stats


def run(root, phase, size):
    identifier = plan(root)
    print("Protocol", identifier, flush=True)
    if phase == "plan":
        return
    if phase == "held" and size != 64:
        raise ValueError("Evaluate task transfer only once training is complete")
    train, camera = training(root, size)
    _, _, large = evaluation.data(root, phase)
    test = gentle_data.dataset(root, phase, large)
    if not set(train["scene"]).isdisjoint(test["scene"]):
        raise ValueError("Overlapping scenes")
    out = root/"feedback/errors"/f"n{size}"/phase
    out.mkdir(exist_ok=True, parents=True)
    meta = {k: test[k] for k in ("task", "scene", "call", "cell", "body")}
    x = evaluation.visible(test, "spatial")
    for tag, goal in targets(preparation(test)).items():
        q = library.Query.build(x, goal)
        forecasts, valid = {}, {}
        for key, seed, forecast, count in predictions(train, camera, q):
            forecasts.setdefault(key, []).append(forecast)
            valid.setdefault(key, []).append(count)
        actual = distances_to_goal(test["displacement"][:, None], goal)[:, 0]
        values = {}
        for key, probs in forecasts.items():
            rows = []
            for r in probs:
                data = library.quality(q, actual, r)
                names = tuple(data)
                rows.append(np.column_stack([goal_average(a) for a in data.values()]))
            values[key] = np.stack(rows)
        result = summarize(test, values, names)
        n = len(train["scene"])//2
        info = dict(spec=identifier, proposals=len(test["scene"]), requested=n*2, accepted=valid, stats=result)
        (out/(tag+".json")).write_text(json.dumps(info, indent=1, allow_nan=False)+"\n")
        np.savez_compressed(out/(tag+".npz"), spec=identifier, best=q.best, gain=q.improvement, support=q.support,
                            names=names, seeds=SEEDS, **meta, **{"risk_"+k: np.stack(v) for k, v in forecasts.items()},
                            **{"metric_"+k: v for k, v in values.items()})
        print(tag, [(k, round(result[k]["brier"]["mean"], 5), round(result[k]["distance"]["mean"], 3))
                    for k in ("shared", "local-unpaired", "local-shuffled", DEFAULT)], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("phase", choices=("plan", "source", "pilot", "held"))
    ap.add_argument("--size", type=int, choices=SIZES, default=64)
    args = ap.parse_args()
    run(args.root, args.phase, args.size)
