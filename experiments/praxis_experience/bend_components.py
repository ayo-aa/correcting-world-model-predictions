"""Decompose induced arm displacement into a constant shift and time-varying motion.

The original delay test chooses two proposals from each recorded episode.
Report each group separately. An exploratory comparison retains pairs whose
CPU movement magnitudes agree to 25 percent. This subset controls only one
measured difference between the two types of proposals.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bend_plan import STEPS, CELLS, CONDITIONS, sha
from bend_score import ACTIONS, FIELDS, controllers
from native_readout import uncertainty


def energy(z):
    return np.mean((z*z).sum(-1), axis=-1)


def split(change, ideal):
    """Compute the exact orthogonal decomposition of squared command error."""
    if change.shape != ideal.shape or change.shape != (STEPS, 3):
        raise ValueError("Expected 24 three-dimensional command differences")
    def separate(z):
        level = np.broadcast_to(z.mean(0), z.shape)
        return level, z-level
    def gain(a, b):
        return energy(b)-energy(a-b)
    shift, shape = separate(change)
    base, rest = separate(ideal)
    np.testing.assert_allclose(energy(change), energy(shift)+energy(shape), atol=1.e-10, rtol=1.e-12)
    np.testing.assert_allclose(gain(change, ideal), gain(shift, base)+gain(shape, rest), atol=1.e-10, rtol=1.e-12)
    def slope(a, b):
        return np.sum(a*b)/max(float((b*b).sum()), 1.e-9)
    return dict(shift_mm=float(np.sqrt(energy(shift))), rms_mm=float(np.sqrt(energy(change))),
                endpoint_mm=float(np.linalg.norm(change[-1])), initial_mm=float(np.linalg.norm(change[0])),
                average_fraction=energy(shift)/max(energy(change), 1.e-9),
                target_fraction=energy(base)/max(energy(ideal), 1.e-9),
                target_rms=float(np.sqrt(energy(ideal))), combined=gain(change, ideal),
                level=gain(shift, base), shape=gain(shape, rest),
                level_slope=slope(shift, base), shape_slope=slope(shape, rest),
                velocity_slope=slope(np.diff(change, axis=0), np.diff(ideal, axis=0)))


def inputs(root):
    data = json.loads((root/"bend-out/summary.json").read_text())
    if len(data["cases"]) != 48:
        raise ValueError("Incomplete intervention series")
    for record in data["cases"]:
        name = record["key"]+"-"+record["category"]+".npz"
        source = root/"bend"/name
        with np.load(source, allow_pickle=False) as a, np.load(root/"bend-out"/name, allow_pickle=False) as b:
            assert str(b["source"]) == sha(source) and str(b["spec"]) == data["spec"]
            np.testing.assert_array_equal(a["cells"], CELLS)
            assert json.loads(str(a["item"]))["seed"] == record["seed"]
            commands = controllers(a["commands"])
            hand = b["motion"].astype(float)*1000.
            target = b["target"].astype(float)*1000.
            errors = np.linalg.norm(hand-target[None, None], axis=-1)
            np.testing.assert_allclose(errors.mean(-1), b["results"][..., FIELDS.index("path_mm")],
                                       atol=1.e-4, rtol=1.e-5)
            yield record, commands, hand, target, errors


def analyze(root):
    result = {}
    for item, commands, hand, target, errors in inputs(root):
        base = commands["raw"][:, :3].astype(float)
        def delta(key):
            return 1000.*(commands[key][:, :3].astype(float)-base)
        desc = {k: float(item[k]) for k in ("rms", "ratio", "motion_mm", "cpu_h100_mm")}
        for key in ("first", "sham", "final", "reverse"):
            parts = split(delta(key), delta("inverse"))
            desc.update({key+"_"+k: float(v) for k, v in parts.items()})
        for queue, tag in enumerate(("repeat", "finish")):
            scores = dict(zip(ACTIONS, errors[queue].mean(-1), strict=True))
            for name, value in scores.items():
                desc[tag+"_"+name] = float(value)
                desc[tag+"_gain_"+name] = float(scores["raw"]-value)
            desc[tag+"_gain_beyond_shift"] = float(scores["mean"]-scores["first"])
            desc[tag+"_gain_beyond_sham"] = float(scores["sham"]-scores["first"])
            desc[tag+"_gain_beyond_ordinary"] = float(scores["ordinary_shift"]-scores["first"])
            desc[tag+"_shape_advantage"] = float(scores["centered"]-scores["first"])
        result.setdefault(item["group"], {}).setdefault(item["key"], {})[item["category"]] = desc
    return result


def summarize(rows, limit=None):
    def matched(item):
        a, b = (item[k]["rms"] for k in CONDITIONS)
        return limit is None or max(a, b) <= limit*min(a, b)
    ids = [k for k, v in rows.items() if matched(v)]
    if not ids:
        return None
    group = np.array([int(key.split("-")[-1]) for key in ids])
    summary = dict(n=len(ids), scenes=len(np.unique(group)), keys=ids, stats={})
    # Report both the point average across episodes and paired uncertainty.
    # A subset can contain one or two episodes per layout, so the bootstrap
    # includes both the within-layout sums and the resampled counts.
    g, code = np.unique(group, return_inverse=True)
    rng = np.random.default_rng(40123)
    draws = rng.integers(len(g), size=(20000, len(g)))
    total = np.bincount(code)[draws].sum(1)
    def interval(v):
        means = np.bincount(code, weights=v)[draws].sum(1)/total
        return [float(v.mean()), *np.quantile(means, [.025, .975]).tolist()]
    for metric in rows[ids[0]][CONDITIONS[0]]:
        x = np.array([[rows[k][c][metric] for k in ids] for c in CONDITIONS])
        estimates = {c: interval(r) for c, r in zip(CONDITIONS, x, strict=True)}
        estimates["gap"] = interval(x[1]-x[0])
        summary["stats"][metric] = estimates
    return summary


def main(root):
    result = analyze(root)
    out = root/"bend-out"
    report = dict(inputs=sha(out/"summary.json"), code=sha(__file__), cases=result,
                  all=summarize(result["held"]), matched=summarize(result["held"], 1.25))
    (out/"components.json").write_text(json.dumps(report, indent=1, allow_nan=False)+"\n")
    for k in ("all", "matched"):
        a = report[k]
        if a is None:
            continue
        print(k, a["n"], a["scenes"], "movements with changing and more consistent directions")
        for label in ("rms", "first_average_fraction", "first_shape", "repeat_gain_first",
                      "repeat_gain_beyond_shift", "repeat_gain_inverse"):
            print(label, *(np.round(x, 3) for x in a["stats"][label].values()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    main(p.parse_args().root)
