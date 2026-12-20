"""Check whether measured memory and an imagined query add value over both cameras.

This exploratory analysis follows the comparison of camera and geometry keys.
Fix k=8. Reuse the original episode split. Rotate the 32 bank scenes in four
groups as a separate sensitivity analysis. Every target uses a disjoint task
and disjoint layouts. No simulated action-pair outcomes update the bank.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from arm_branches import BASE, PROBES
from arm_coupling import tool
from arm_data import prepare
from color_evidence import TRACK_TIMES
from episodic_memory import TIMES, make_prior, memory_values, distance, first_per_episode
from image_tracks import read_colors
from native_readout import uncertainty
from surface_analysis import sha
from tracker_analysis import read_points

COUNT = 8
PAIRS = (
    ("current", "forecast"), ("wrong_forecast", "forecast"),
    ("current", "taps"), ("measured_none", "forecast"),
    ("imagined_only", "forecast"), ("imagined_current", "current"),
    ("wrong_experience", "forecast"), ("current", "current_error"),
    ("forecast", "forecast_error"), ("forecast", "current_error"),
    ("current", "current_blend"), ("direct_video", "forecast"),
    ("current", "forecast_blend"), ("forecast", "forecast_blend"),
    ("full", "full_video"), ("full", "full_taps"),
    ("current", "full"), ("forecast", "full_video"),
    ("finger_now", "forecast"), ("finger_end", "forecast"),
    ("geometry", "current"), ("geometry", "geometry_video"),
    ("now_wrong", "current"), ("geometry_video", "forecast"),
    ("near_video", "forecast"), ("relative_history", "relative_video"),
)


def groups(p, name):
    if name in ("pilot", "eval"):
        yield p.split == "train", p.split == name
    elif name == "rotation":
        for j in range(4):
            fold = ((p.seed-2100)//8 == j) & (p.split == "train")
            yield (p.split == "train") & ~fold, fold
    else:
        raise KeyError(name)


def previous(p, values, available):
    # Use the last completed call from the same trial. Ignore its alternative actions.
    out = np.zeros((len(values), 2))
    k = np.flatnonzero(p["call"] > 0)
    np.testing.assert_array_equal(p.group[k], p.group[k-1])
    np.testing.assert_array_equal(p["call"][k]-1, p["call"][k-1])
    assert np.all(p["tick"][k]-p["tick"][k-1] >= 19)
    out[k, 0] = np.where(available[k-1], values[k-1], 0.)
    out[k, 1] = available[k-1]
    return out


def find(keys, prior, tr, te, seen, history, group):
    x = {k: distance(a[tr], a[te]) for k, a in keys.items() if k != "pixels"}
    flat = x["geometry"] + x["camera"]
    complete = flat + x["commands"]
    past = complete + distance(history[tr], history[te])
    trial = x["video"]
    dis = sum(distance(keys[k][tr], keys[k][tr]) for k in ("geometry", "camera"))
    dis[group[:, None] == group[None, :]] = np.inf
    choice = dis.argmin(1)
    assert np.all(group != group[choice])
    designs = dict(geometry=x["geometry"], geometry_video=x["geometry"]+trial,
                   current=flat, forecast=flat+trial, wrong_forecast=flat+trial[:, choice],
                   taps=flat+x["taps"], full=complete, full_video=complete+trial,
                   full_taps=complete+x["taps"], relative_history=past, relative_video=past+trial)
    selections = {name: first_per_episode(d, group, COUNT) for name, d in designs.items()}
    output = {name: seen[ix].mean(1) for name, ix in selections.items()}
    v = prior.approximate[tr]
    q = prior.approximate[te]
    for key in ("current", "forecast"):
        ix = selections[key]
        output[key+"_error"] = np.clip(q+(seen-v)[ix].mean(1), 0., 1.)
        output[key+"_blend"] = .5*(output[key]+q)
    ix = selections["forecast"]
    output.update(direct_video=q, imagined_only=v[ix].mean(1),
                  imagined_current=v[selections["current"]].mean(1),
                  wrong_experience=seen[choice[ix]].mean(1),
                  now_wrong=seen[choice[selections["current"]]].mean(1),
                  measured_none=prior.geometry[tr][ix].mean(1),
                  near_video=.5*(prior.geometry[te]+q))
    return output, {k: tr[i] for k, i in selections.items()}


def predict(p, pres, tr_mask, te_mask, observed, valid, past):
    rows = np.flatnonzero(te_mask & pres.usable)
    assert set(p.seed[tr_mask]).isdisjoint(p.seed[te_mask])
    result = {}
    choices = {}
    for task in np.unique(p.task):
        tr = np.flatnonzero(tr_mask & (p.task != task) & valid & pres.usable)
        where = np.flatnonzero(p.task[rows] == task)
        te = rows[where]
        values, selection = find(pres.keys, pres, tr, te, observed[tr], past, p.group[tr])
        values.update(finger_now=p["hand0"][te, -1].clip(0., 1.),
                      finger_end=p["commands"][te, TIMES[-1]-1, -1].clip(0., 1.))
        for k, a in values.items():
            result.setdefault(k, np.full(len(rows), np.nan))[where] = a
        for k, a in selection.items():
            choices.setdefault("indices_"+k, np.full((len(rows), COUNT), -1))[where] = a
    for cols in choices.values():
        assert (cols >= 0).all()
        assert np.all(p.task[rows, None] != p.task[cols])
        assert set(p.seed[cols].ravel()).isdisjoint(p.seed[rows])
    for a in result.values():
        assert np.all((0. <= a) & (a <= 1.))
    return dict(rows=rows, obj=pres.chosen[rows], **result, **choices)


def process(p, mask, real, dream, split):
    prior = make_prior(p, mask, real, dream)
    times = [TRACK_TIMES.index(t) for t in (0,)+TIMES]
    j = [p.index(t) for t in TIMES]
    v, ok = memory_values(prior, np.arange(len(p.task)), p["hand0"], p["hand"][:, j],
                          real[:, times, 0, 0])
    old = previous(p, v, ok & prior.usable)
    result = [predict(p, prior, a, b, v, ok, old) for a, b in groups(p, split)]
    return {k: np.concatenate([a[k] for a in result]) for k in result[0]}

def evaluate(table, predictions):
    p = table.p
    data = predictions.copy()
    rows = data.pop("rows")
    objects = data.pop("obj")
    assert len(np.unique(rows)) == len(rows)
    q = tool(table.arm[rows, len(PROBES):, TIMES[-1]-1])
    scale = 1000.*(q[:, ::2]-q[:, 1::2])
    realized = table.y[rows, BASE, :, objects]
    truth = realized[:, ::2]-realized[:, 1::2]
    errors = {k: np.linalg.norm(truth-scale*v[:, None, None], axis=-1)
              for k, v in data.items() if not k.startswith("indices_")}
    group = p.group[rows]
    ids = np.unique(group)
    scene = np.array([p.meta[i]["scene"] for i in ids])
    task = np.array([p.meta[i]["task"] for i in ids])
    assert all(np.sum(scene == s) == 2 for s in np.unique(scene))
    episode = lambda x: np.array([x[group == i].mean() for i in ids])
    means = {k: episode(x) for k, x in errors.items()}
    info = {}
    for name in ("all", *np.unique(task)):
        i = np.ones_like(scene, bool) if name == "all" else task == name
        info[str(name)] = dict(n=int(i.sum()), error={k: float(a[i].mean()) for k, a in means.items()},
            rms={k: float(np.sqrt(episode(x*x)[i].mean())) for k, x in errors.items()},
            intervals={a+"-"+b: uncertainty(scene[i], means[a][i]-means[b][i]) for a, b in PAIRS},
            wins={a+"-"+b: int(np.sum(means[a][i] > means[b][i])) for a, b in PAIRS})
    report = dict(**predictions, scene=p.seed[rows], task=p.task[rows], call=p["call"][rows],
                  group=group, effect=truth, scale=scale, **{"error_"+k: v for k, v in errors.items()})
    return info, report


def run(root, out):
    out.mkdir(parents=True, exist_ok=True)
    spec = dict(code={k: sha(Path(__file__).with_name(k)) for k in
                      ("memory_controls.py", "episodic_memory.py")},
                purpose="Explore stronger controls after seeing the primary retrieval comparison",
                selected=COUNT, pairs=PAIRS, focus=["current-forecast", "imagined_only-forecast"],
                groups="Evaluate 8 scenes per task. Rotate 32 bank scenes in 4 groups of 8.",
                update="All except relative_history and relative_video ignore previous target outcomes.")
    path = out/"protocol.json"
    if path.exists() and json.loads(path.read_text()) != json.loads(json.dumps(spec)):
        raise ValueError("Control plan changed")
    path.write_text(json.dumps(spec, indent=2)+"\n")
    table = prepare(root, TIMES[-1])
    for mode, reader in [("point", read_points), ("color", read_colors)]:
        a, b = reader(table.p, root/"colors")
        for split in ("pilot", "eval", "rotation"):
            planned = process(table.p, table.mask, a, b, split)
            info, data = evaluate(table, planned)
            dst = out/(mode+"-"+split)
            dst.with_suffix(".json").write_text(json.dumps(info, indent=2, allow_nan=False)+"\n")
            np.savez_compressed(dst.with_suffix(".npz"), **data)
            print(mode, split, len(planned["rows"]), info["all"]["intervals"]["current-forecast"],
                  flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.root, a.out)
