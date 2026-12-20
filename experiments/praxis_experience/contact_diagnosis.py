"""Post hoc diagnostic of grip effects and physical contact during short movements.

The contact bitmask belongs only to this evaluator. Bits 0 and 1 denote
the left and right finger pads at a control step. Substeps within a control
step are unavailable. A change in contact can accompany other changes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from motion_sensitivity import vector
from response_score import stable_mix

LIMITS = (0., .5, 1., 2., 5., 10.)


def diagnose(q):
    d = np.linalg.norm(vector(q["displacement"]), axis=-1)
    pad = q["contact"] & 3
    if pad.shape != (len(d), 23, 13):
        raise ValueError("Expected all paired grip settings and 13 contact readouts")
    np.testing.assert_array_equal(pad[:, :, 0], np.broadcast_to(pad[:, :1, 0], pad[:, :, 0].shape))
    left, right = pad[:, 7:13], pad[:, 13:19]
    changed = (left != right).any(-1)
    bilateral = ((left == 3) != (right == 3)).any(-1)
    touching = ((left == 0) != (right == 0)).any(-1)
    groups = dict(all=np.ones(len(d), bool))
    groups.update({str(k): q["task"] == k for k in np.unique(q["task"])})
    result = {}
    for group, rows in groups.items():
        v = d[rows]
        w = stable_mix(q["task"][rows], q["scene"][rows], int(rows.sum()))
        mean = lambda a: float(np.einsum("i,i->", w, a.mean(1)))
        t = dict(states=len(v), paths=v.size, any_pad_change=int(changed[rows].sum()),
                 both_pads_change=int(bilateral[rows].sum()), any_touch_change=int(touching[rows].sum()),
                 mean_size=mean(v), exact_zero=int((v == 0.).sum()),
                 percentiles=np.percentile(v, [25, 50, 75, 95]).tolist())
        for lim in LIMITS:
            active = v > lim
            t[f"over_{lim:g}"] = dict(states=int(active.any(-1).sum()), paths=int(active.sum()),
                    weighted=mean(active), pad=int((active & changed[rows]).sum()),
                    both=int((active & bilateral[rows]).sum()), touch=int((active & touching[rows]).sum()))
        result[group] = t
    return result


def isolations(q):
    order = list(q["conditions"])
    labels = list(q["names"])
    methods = [k[6:] for k in q if k.startswith("score_")]
    out = {}
    for task in ["all", *sorted(set(q["task"]))]:
        rows = np.ones(len(q["task"]), bool) if task == "all" else q["task"] == task
        w = stable_mix(q["task"][rows], q["scene"][rows], int(rows.sum()))
        temp = {}
        for k in methods:
            v = q["score_"+k][:, rows].mean(0)
            temp[k] = {s: float(x) for s, x in zip(labels, np.einsum("i,ij->j", w, v), strict=True)}
        for j, s in enumerate(order):
            a = q["measured"][rows, j]
            mag = np.linalg.norm(a[:, 1]-a[:, 0], axis=-1)
            temp.setdefault("paths", {})[s] = dict(count=mag.size, over_5=int((mag > 5.).sum()),
                                                    states=int((mag > 5.).any(-1).sum()))
        out[str(task)] = temp
    return out


def main(root, phase):
    src = root/"feedback"
    out = src/"isolate"/phase
    with np.load(src/"small"/(phase+".npz"), allow_pickle=False) as a, np.load(out/"estimates.npz", allow_pickle=False) as b:
        for k in ("scene", "task", "call", "cell", "body"):
            np.testing.assert_array_equal(a[k], b[k])
        np.testing.assert_array_equal(vector(a["displacement"]), b["measured"][:, 3, 1]-b["measured"][:, 3, 0])
        result = dict(contacts=diagnose(dict(a)), contrasts=isolations(dict(b)))
    (out/"contacts.json").write_text(json.dumps(result, indent=1, allow_nan=False)+"\n")
    print(phase, result["contacts"]["all"])


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("root", type=Path)
    arg.add_argument("phase", choices=("pilot", "source", "held"))
    a = arg.parse_args()
    main(a.root, a.phase)
