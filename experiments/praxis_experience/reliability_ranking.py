"""Measure error forecasting, within-state ranking and physical consequences separately."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from reliability_plan import plan, DRAWS, SEED, model
from reliability_capture import sha
from response_score import stable_mix
from loop_plan import NEW_TASKS, ORIGINS

PROXY = ("combined", "command", "video", "geometry", "energy", "motion", "travel", "state")
VIEWS = ("both", "exterior", "wrist", "post")


def probabilities(x):
    if x.ndim != 2 or not np.isfinite(x).all() or x.shape[1] < 2:
        raise ValueError("Use one finite score for every option in a comparison")
    mask = x == x.min(axis=1, keepdims=True)
    return mask/mask.sum(1, keepdims=True)


def compare(s, y, physical):
    """Score true outcomes after choosing. Resolve ties by uniform randomization."""
    if y.shape != s.shape or not np.isfinite(y).all():
        raise ValueError("Pair every pre-execution score with a result")
    w = probabilities(s)
    truth = y == y.min(1, keepdims=True)
    def expected(a):
        return (w*a).sum(1)
    def saving(a):
        return a.mean(1)-expected(a)
    values = dict(credit=expected(truth)-(truth.sum(1)==s.shape[1])*(1.-1./s.shape[1]),
                  saved=saving(y), opportunity=y.mean(1)-y.min(1), total=y.mean(1),
                  tied=(s==s.min(1, keepdims=True)).sum(1)>1, mean=expected(y))
    for k, a in physical.items():
        if a.shape != s.shape or not np.isfinite(a).all():
            raise ValueError("Misaligned physical outcomes")
        values[k] = expected(a)
        values[k+"_delta"] = -saving(a)
        values[k+"_varies"] = a.max(1) != a.min(1)
        values[k+"_maximum"] = a.max(1)
    return values


def scalar(x, view):
    if x.shape[-2:] != (3, 2):
        raise ValueError("Three paired image samples from two views required")
    if view in ("both", "post"):
        return x.mean((-1,-2))
    return x[..., VIEWS.index(view)-1].mean(-1)


def mix(data, name, methods, y, view, physical):
    pairs = model.PAIRS[name] if name != "four" else ((0, 1, 2, 3),)
    def cells(a):
        return a.reshape(-1, 5)
    values = {}
    for k in (*PROXY, "oracle"):
        rows = []
        for ix in pairs:
            loss = cells(y)[:, ix]
            score = loss if k == "oracle" else cells(scalar(methods[k], view))[:, ix]
            if k in ("video", "state", "motion") and name == "action":
                np.testing.assert_array_equal(score[:, 0], score[:, 1])
            row = compare(score, loss, {m: cells(z)[:, ix] for m, z in physical.items()})
            rows.append(row)
        values[k] = {p: np.mean([r[p] for r in rows], axis=0) for p in rows[0]}
    for a, b in (("combined", "command"), ("combined", "video"), ("combined", "energy"),
                 ("combined", "travel"), ("geometry", "command"), ("geometry", "energy")):
        values[a+"-"+b] = {p: v-values[b][p] for p,v in values[a].items()}
    assert all(len(u["credit"]) == len(data["task"])//5 for u in values.values())
    return values


def group_matrix(task, scene, unit):
    keys = np.unique(unit)
    w = np.zeros((len(keys), len(task)))
    for j, label in enumerate(keys):
        i = unit == label
        w[j, i] = stable_mix(task[i], scene[i], int(i.sum()))
    np.testing.assert_allclose(w.mean(0), stable_mix(task, scene, len(task)), atol=1.e-12)
    return keys, w


def report(groups, interval):
    """Input shape is independent units by compared quantities."""
    u = len(groups)
    avg = groups.mean(0)
    if interval:
        rng = np.random.default_rng(SEED)
        w = rng.multinomial(u, np.ones(u)/u, size=DRAWS)
        samples = np.einsum("si,ij->sj", w, groups)/u
        bounds = np.percentile(samples, [2.5, 97.5], axis=0)
        return np.concatenate((avg[None], bounds)).T.tolist()
    return avg[:, None].tolist()


def summarize(records, w, intervals):
    result = {}
    for k, r in records.items():
        x = np.column_stack(list(r.values()))
        groups = np.einsum("si,ij->sj", w, x)
        result[k] = dict(zip(r.keys(), report(groups, intervals), strict=True))
    return result


def physical(x):
    return dict(object_mm=np.linalg.norm(x["object_delta"], axis=1),
        pinch_mm=np.linalg.norm(x["pinch_delta"], axis=1),
        success=x["success_final"], seen=x["success_seen"], failed=x["failed_final"],
        image_change=scalar(x["persistence"], "both"))


def calibration(data, pred, w, intervals):
    scores = {}
    for view in VIEWS:
        obs = scalar(data["post" if view == "post" else "loss"], view)
        rows = {}
        for k in model.LEARNED+("motion", "constant"):
            estimate = scalar(pred[k], view)
            delta = estimate-obs
            rows[k] = dict(squared=delta**2, absolute=np.abs(delta), error=delta, target=obs)
        for a,b in (("combined","command"), ("combined","video"), ("video","state"),
                    ("combined","state"), ("geometry","command")):
            rows[a+"-"+b] = {key: v-rows[b][key] for key,v in rows[a].items()}
        scores[view] = summarize(rows, w, intervals)
    return scores


def h100(root, out, spec, source, predictor):
    for name in ("pilot", "eval"):
        d = model.part(source, name)
        if not predictor.scenes.isdisjoint(d["scene"]):
            raise ValueError("Training and testing scenes coincide")
        groups, w = group_matrix(d["task"], d["scene"], d["scene"])
        pred = predictor(model.permitted(d))
        np.savez_compressed(out/("h100-"+name+".npz"), spec=spec, task=d["task"], scene=d["scene"],
                            call=d["call"], truth=d["loss"], **pred)
        info = dict(spec=spec, code=sha(__file__), groups=groups.tolist(), calls=len(d["call"]),
                    results=calibration(d, pred, w, True))
        (out/("h100-"+name+".json")).write_text(json.dumps(info, indent=1, allow_nan=False)+"\n")
        print(name, info["calls"], {k: round(r["absolute"][0], 2) for k,r in info["results"]["both"].items()})


def cross(root, out, spec, predictor, complete):
    d = model.alternatives(root, complete)
    for name in (("source", "held") if complete else ("source",)):
        x = model.part(d, name)
        if len(x["task"]) == 0:
            continue
        if not predictor.scenes.isdisjoint(x["scene"]):
            raise ValueError("Training and test scenes overlap")
        pred = predictor(model.permitted(x))
        for k, v in {**pred, **physical(x)}.items():
            np.testing.assert_array_equal(v[::5], v[4::5], err_msg=k)
        task, scene = x["task"][::5], x["scene"][::5]
        units = task if name == "held" else scene
        if complete:
            groups, w = group_matrix(task, scene, units)
        else:
            groups = np.array(["partial"])
            w = stable_mix(task, scene, len(task))[None]
        prefix = "cross-"+name+("" if complete else "-partial")
        np.savez_compressed(out/(prefix+".npz"), spec=spec, task=task, scene=scene, call=x["call"][::5],
                            truth=x["loss"], post=x["post"], **physical(x), **pred)
        results = {}
        for view in VIEWS:
            y = scalar(x["post" if view == "post" else "loss"], view)
            for factor in ("action", "video", "four"):
                raw = mix(x, factor, pred, y, view, physical(x))
                results[view+"_"+factor] = summarize(raw, w, complete and view == "both")
        for tag in ("action", "video", "four"):
            table = results["both_"+tag]
            print(name, tag, "calls", len(task), {k: round(v["credit"][0], 3) for k,v in table.items()
                    if k in PROXY}, flush=True)
        report_data = dict(spec=spec, complete=complete, groups=groups.tolist(), calls=len(task),
                           tasks=sorted(set(map(str, task))), code=sha(__file__), results=results)
        (out/(prefix+".json")).write_text(json.dumps(report_data, indent=1, allow_nan=False)+"\n")


def main(root, mode):
    spec = plan(root)
    print("Protocol", spec, "scorer", sha(__file__), flush=True)
    out = root/"reliability-analysis"
    source = model.source(root)
    predictor = model.Predict(model.part(source, "train"))
    if mode == "h100":
        h100(root, out, spec, source, predictor)
    else:
        cross(root, out, spec, predictor, mode == "complete")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("mode", choices=("h100", "partial", "complete"))
    a = p.parse_args()
    main(a.root, a.mode)
