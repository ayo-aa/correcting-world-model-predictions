"""Attach held movements to previously checked observations and alternative states."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import gentle_motion as small
from partial_execution import H, CUT, END, sha
from response_data import PINCH


CLUSTER_RAMP = np.array([0, 0.03549382716049382, 0.2098765432098765, 0.5, 0.7901234567901232, 0.9645061728395055,
                         1., 1., 1., 1., 1., 1.])


def recorded_spec(out):
    """Reconstruct the cluster's exact JSON including its last-bit ramp rounding."""
    import hashlib
    import json
    small.freeze(out)
    p = json.loads((out/"plan.json").read_text())
    np.testing.assert_allclose(p["ramp"], CLUSTER_RAMP, atol=1.e-15, rtol=0.)
    p["ramp"] = CLUSTER_RAMP.tolist()
    digest = hashlib.sha256((json.dumps(p, indent=2, sort_keys=True)+"\n").encode()).hexdigest()
    if digest != "f2b9e75b3789976ebe71449dd35aba519205d02c710711575a72b28278623738":
        raise ValueError("Expected the exact simulation protocol from the CPU job")
    return digest


def proposals(p):
    curves = []
    grip = []
    for j, row in enumerate(p["cmd"]):
        np.testing.assert_array_equal(row.astype("f4"), row)
        from unittest.mock import patch
        u, g = small.schedule(row[CUT:END].astype("f4"))
        with patch.object(small, "RAMP", CLUSTER_RAMP):
            generated, grip_ref = small.schedule(row[CUT:END].astype("f4"))
        np.testing.assert_array_equal(u, generated)
        np.testing.assert_array_equal(g, grip_ref)
        tip = u[..., :3].astype(float)+PINCH*u[..., [5, 8, 11]].astype(float)
        curves.append(1000.*(tip-p["pinch"][j, -1]))
        grip.append(np.clip(g, 0., 1.))
    a, b = np.stack(curves), np.stack(grip)
    np.testing.assert_array_equal(a[:, 0], p["request"][:, 0])
    np.testing.assert_array_equal(b[:, 0], p["finger"][:, 0])
    return a, b


def validate(path, ref, source, spec):
    with np.load(path, allow_pickle=False) as s, np.load(ref, allow_pickle=False) as c:
        assert bool(s["verified"]) and bool(c["verified"]) and str(s["protocol"]) == spec
        assert str(s["source"]) == str(c["source"]) == sha(source)
        np.testing.assert_array_equal(s["actions"], small.GRID)
        for k in ("initial", "tick", "call", "cell", "scene", "task", "objects"):
            np.testing.assert_array_equal(s[k], c[k])
        for k in ("positions", "outcome", "events", "contacts"):
            np.testing.assert_array_equal(s[k][:, 0], c[k][:, 0])
        first = s["positions"][:, :1, 0]
        np.testing.assert_array_equal(s["positions"][:, :, 0],
                                      np.broadcast_to(first, s["positions"][:, :, 0].shape))
        return dict(s)


def combine(root, kind, p):
    """Verify native trajectories byte-for-byte against the previous simulation."""
    if kind not in ("archive", "cross") or "train" in p["split"]:
        raise ValueError("Small movements are a test set")
    spec = recorded_spec(root/"feedback/small"/kind)
    ids = {k: j for j, k in enumerate(zip(p["task"], p["scene"], p["call"], p["cell"], strict=True))}
    n = len(ids)
    assert n == len(p["scene"])
    k = len(small.GRID)
    hit = np.zeros(n, bool)
    y = np.zeros((n, k, 3))
    contact = np.zeros((n, k, H+1), np.uint8)
    events = np.zeros((n, k, H+1, 4), bool)
    job = np.zeros(n, int)
    incoming = root/("tapes" if kind == "archive" else "cross")
    for path in sorted((root/("small-"+kind)).glob("*.npz")):
        f = validate(path, root/("continuation-"+kind)/path.name, incoming/path.name, spec)
        for i, (call, cell) in enumerate(zip(f["call"], f["cell"], strict=True)):
            key = (str(f["task"]), int(f["scene"]), int(call), int(cell))
            if key not in ids:
                continue
            j = ids[key]
            if hit[j]:
                raise ValueError("Repeated small intervention")
            hit[j] = True
            which = list(f["objects"]).index(p["body"][j])
            x = f["positions"][i, :, :, which]
            y[j] = 1000.*(x[:, -1]-x[:, 0])
            contact[j] = f["contacts"][i, :, :, which]
            events[j] = f["events"][i]
            job[j] = int(f["job"])
    if not hit.all():
        raise ValueError(f"Still missing {n-int(hit.sum())} decisions")
    np.testing.assert_array_equal(y[:, 0], p["displacement"][:, 0])
    np.testing.assert_array_equal(contact[:, 0], p["contact"][:, 0])
    np.testing.assert_array_equal(events[:, 0].any(1), p["flags"][:, 0])
    request, finger = proposals(p)
    return dict(displacement=y, contact=contact, events=events, flags=events.any(2), source_job=job,
                request=request, finger=finger, **{a: p[a] for a in ("task", "scene", "call", "cell", "body")})


def dataset(root, phase, p):
    path = root/"feedback/small"/(phase+".npz")
    if not path.exists():
        kind = "cross" if phase == "held" else "archive"
        small_data = combine(root, kind, p)
        with path.open("xb") as stream:
            np.savez_compressed(stream, **small_data, code=sha(__file__))
    with np.load(path, allow_pickle=False) as saved:
        if str(saved["code"]) != sha(__file__):
            raise ValueError("The small adjustment loader changed")
        for k in ("task", "scene", "call", "cell", "body"):
            np.testing.assert_array_equal(p[k], saved[k])
        np.testing.assert_array_equal(saved["displacement"][:, 0], p["nominal"])
        keys = ("hand", "pinch", "cmd", "past", "dream", "now", "motion", "nominal",
                "all_now", "all_forecast", "split")
        return dict(**{k: p[k] for k in keys}, **{k: saved[k] for k in saved if k != "code"})


if __name__ == "__main__":
    import motion_evaluation as evaluation
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("phase", choices=("pilot", "source", "held"))
    a = ap.parse_args()
    _, _, query = evaluation.data(a.root, a.phase)
    z = dataset(a.root, a.phase, query)
    print("Verified", len(z["scene"]), z["request"].shape, np.unique(z["source_job"]))
