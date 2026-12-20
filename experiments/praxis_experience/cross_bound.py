"""Measure action differences that one shared point forecast cannot distinguish.

Take a matched pair of actions with identical context, video latent and RGB.
For any identical point prediction across the pair, the average prediction
error over the two actions is at least half the distance between outcomes.
The norm for object positions is the maximum Euclidean error over the same
list of objects. A midpoint predictor with access to both true endpoints
attains the lower bound for this one pair. No training algorithm sees it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from cross_score import COLUMNS, PAIRS
from loop_plan import sha


def diameter(a, b):
    """Euclidean error of the most displaced object, at each time in mm."""
    if a.shape != b.shape or a.ndim != 3 or a.shape[2] != 3 or not a.shape[1]:
        raise ValueError("Require two aligned time by object by coordinate arrays")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Missing physical state")
    return np.linalg.norm(a-b, axis=2).max(axis=1)*1000.


def shared(data, u, v):
    for key in ("video_seeds", "video_noise", "latent_hash", "imagined"):
        np.testing.assert_array_equal(data[key][u], data[key][v])
    if data["action_seeds"][u] == data["action_seeds"][v]:
        raise ValueError("Expected different action draws")
    if data["action_noise"][u] == data["action_noise"][v]:
        raise ValueError("The action noise is identical")
    a, b = data["positions"][[u, v]]
    np.testing.assert_array_equal(a[0], b[0])
    if len(a) != 25:
        raise ValueError("Require a shared start and 24 commands")
    d = diameter(a, b)
    mid = .5*(a+b)
    np.testing.assert_allclose(d/2., diameter(mid, b), atol=1.e-8)
    np.testing.assert_allclose(d/2., diameter(mid, a), atol=1.e-8)
    success = data["success"][[u, v]]
    hand = np.linalg.norm(data["pinch"][u, 1:]-data["pinch"][v, 1:], axis=-1)*1000.
    return dict(u=u, v=v, separation=d.tolist(), endpoint=float(d[-1]),
                last_frame=float(d[21]), peak=float(d.max()), path=float(d[1:].mean()),
                pinch_path=float(hand.mean()), any_status=bool((success[0] != success[1]).any()),
                end_status=bool(success[0, -1] != success[1, -1]))


def collect(root):
    base = root/"cross-audit"
    with np.load(base/"measures.npz", allow_pickle=False) as f:
        names = list(zip(f["task"], f["scene"], f["call"], strict=True))
        x = f["physical"][:, 2:4]
    if len(set(names)) != len(names) or not names:
        raise ValueError("Require unique calls")
    rows = []
    keys = ("video_seeds", "video_noise", "latent_hash", "imagined", "action_seeds",
            "action_noise", "positions", "success", "pinch")
    for j, (t, s, c) in enumerate(names):
        file = root/"cross"/f"{t}-{s}-{c}.npz"
        with np.load(base/"stats"/file.name, allow_pickle=False) as ref:
            if sha(file) != str(ref["source"]):
                raise ValueError("Record changed after scoring")
        with np.load(file, allow_pickle=False) as f:
            data = {k: f[k] for k in keys}
        for k, (u, v) in enumerate(PAIRS["action"]):
            record = shared(data, u, v)
            for field, dst in (("object_mm", "path"), ("object_peak_mm", "peak"),
                               ("object_final_mm", "endpoint"), ("pinch_mm", "pinch_path")):
                np.testing.assert_allclose(record[dst], x[j, k, COLUMNS.index(field)], atol=1.e-8)
            rows.append(dict(task=str(t), scene=int(s), call=int(c), **record))
    return rows


def report(root, out):
    rows = collect(root)
    summaries = {}
    for field in ("endpoint", "last_frame", "path", "peak", "pinch_path"):
        d = np.array([r[field] for r in rows])
        summaries[field] = dict(mean=float(d.mean()), median=float(np.median(d)), bound=float(.5*d.mean()),
                                above_five=int((d > 5.).sum()), above_ten=int((d > 10.).sum()))
    result = dict(calls=len(rows)//2, tasks=len({r["task"] for r in rows}), pairs=len(rows),
                 code=sha(__file__), measures=sha(root/"cross-audit/measures.npz"),
                 any_status=sum(r["any_status"] for r in rows), end_status=sum(r["end_status"] for r in rows),
                 summary=summaries)
    print(json.dumps(result, indent=1))
    result["rows"] = rows
    path = out/f"action-pairs-{len(rows)//2}.json"
    text = json.dumps(result, indent=1, allow_nan=False)+"\n"
    if path.exists() and path.read_text() != text:
        raise ValueError("An earlier analysis differs")
    if not path.exists():
        path.write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    report(args.root, args.out)
