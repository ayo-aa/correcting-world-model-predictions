"""Audit a matched set of training actions and separate sensors from truth.

All ten outcomes stay in the simulator archive. A learning policy decides
which measurement to request before the recorder reveals that measurement.
The original tape, replay and sensor files must describe the same state.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from measured_feedback import source, KEYS
from partial_execution import CUT, END, H, sha
from recorded_motion import preparation
from response_data import PINCH, subset
from sensor_geometry import position
from sensor_pairs import pick, visible, name
from spectrum_capture import MODES, TASKS, plan, schedule

COUNT = len(MODES)
FIELDS = KEYS+("body", "hand", "pinch", "cmd", "now", "dream", "all_now", "all_forecast")


def measure(x, selected, hand, camera):
    n = len(selected)
    if hand.shape != (n, COUNT+1, 8) or camera.shape != (n, COUNT+1, 2, 2, 3, 8):
        raise ValueError("Invalid sensor dimensions")
    np.testing.assert_array_equal(x["hand"], hand[:, 0])
    anchor = position(x["hand"], x["now"])
    observed = position(hand, pick(camera[:, :, 0], selected))
    ok = observed["valid"][:, 1:] & observed["valid"][:, :1]
    movement = 1000.*(observed["point"][:, 1:]-observed["point"][:, :1])
    same = anchor["valid"] & observed["valid"][:, 0]
    gap = 1000.*np.linalg.norm(anchor["point"]-observed["point"][:, 0], axis=-1)
    return dict(ok=ok, motion=np.where(ok[..., None], movement, 0.), selected=selected,
                drift=np.where(same, gap, 0.), observed=same, sensor=hand[:, 1:].copy())


def verify(src, f, ref, tape, identifier, reference):
    if set(src["split"]) != {"train"} or str(f["task"]) not in TASKS or not 2100 <= int(f["scene"]) < 2132:
        raise ValueError("Only training recordings are eligible")
    if str(f["protocol"]) != identifier or str(ref["protocol"]) != reference or not bool(ref["verified"]):
        raise ValueError("Missing replay verification")
    if str(f["source"]) != str(ref["source"]):
        raise ValueError("Inconsistent tape digests")
    for k in ("task", "scene", "call"):
        np.testing.assert_array_equal(src[k], f[k])
    for k in ("task", "scene", "objects", "call", "tick"):
        np.testing.assert_array_equal(ref[k], f[k])
    np.testing.assert_array_equal(tape["start"][f["call"]]+CUT, f["tick"])
    np.testing.assert_array_equal(f["modes"], MODES)
    n = len(src["scene"])
    for k, shape in (("actual", (n, COUNT+1, len(f["objects"]), 3)), ("flags", (n, COUNT, 4)),
                     ("arm", (n, COUNT, H, 12)), ("grip", (n, COUNT, H)), ("design", (n, 5))):
        if f[k].shape != shape or not np.isfinite(f[k]).all():
            raise ValueError(f"Invalid {k}")
    for j, call in enumerate(src["call"]):
        a, g, design = schedule(src["cmd"][j, CUT:END].astype("f4"), str(f["task"]), int(f["scene"]), call)
        for key, expected in (("arm", a), ("grip", g), ("design", design)):
            np.testing.assert_array_equal(f[key][j], expected)
    for j, k in ((0, 0), (1, -1)):
        np.testing.assert_array_equal(f["actual"][:, j], ref["positions"][:, 0, k])
    np.testing.assert_array_equal(f["sensor"][:, 1][:, [0, 1, 2, 7]], ref["outcome"][:, 0, -1])


def episode(root, src, path, identifier, reference):
    record = root/"tapes"/path.name
    ref = root/"continuation-archive"/path.name
    with np.load(path, allow_pickle=False) as raw:
        f = dict(raw)
    if str(f["source"]) != sha(record) or str(f["reference"]) != sha(ref):
        raise ValueError("Original recording or simulation digest differs")
    with np.load(ref, allow_pickle=False) as b, np.load(record, allow_pickle=False) as tape:
        verify(src, f, b, tape, identifier, reference)
    cmd = f["arm"].astype(float)
    tip = cmd[..., :3]+PINCH*cmd[..., [5, 8, 11]]
    request = 1000.*(tip-src["pinch"][:, -1, None, None])
    grip = np.clip(f["grip"], 0., 1.)
    np.testing.assert_array_equal(request[:, 0], src["request"][:, 0])
    np.testing.assert_array_equal(grip[:, 0], src["finger"][:, 0])
    obs, idx = visible(preparation(src), src["all_now"], src["all_forecast"], "spatial")
    sensor = measure(obs, idx, f["sensor"], f["camera"])
    # Keep scoring labels out of the camera measurements and candidate inputs.
    obj = [list(f["objects"]).index(k) for k in src["body"]]
    xyz = f["actual"][np.arange(len(obj)), :, obj]
    y = 1000.*(xyz[:, 1:]-xyz[:, :1])
    np.testing.assert_array_equal(y[:, 0], src["nominal"])
    data = dict(request=request, finger=grip, displacement=y, design=f["design"], flags=f["flags"],
                capture=np.repeat(f["job"], len(idx)))
    data.update({k: src[k] for k in FIELDS})
    return data, sensor


def gather(root, complete=True):
    out = root/"feedback/spectrum"
    identifier, reference = plan(out)
    src = source(root)
    x = subset(src, src["split"] == "train")
    paths = sorted((root/"spectrum").glob("*.npz"))
    names = np.array([f"{t}-{s}.npz" for t, s in zip(x["task"], x["scene"], strict=True)])
    present = np.isin(names, [p.name for p in paths])
    if complete and not present.all():
        raise ValueError("Training collection is incomplete")
    if not paths or any(p.name not in names for p in paths):
        raise ValueError("Unknown training episode")
    items = [episode(root, subset(x, names == p.name), p, identifier, reference) for p in paths]
    data, camera = tuple({k: np.concatenate([v[k] for v in z]) for k in z[0]}
                         for z in zip(*items, strict=True))
    for key in KEYS:
        np.testing.assert_array_equal(x[key][present], data[key])
    if complete and (len(paths) != 64 or len(data["scene"]) != 1020):
        raise ValueError("Expected all 64 recordings")
    return data, camera, identifier


def audit(b, z):
    same = name(z["selected"]) == np.char.partition(b["body"], "_")[:, 0]
    print("Available states", len(same), "same color", same.sum(), "flags", b["flags"].sum((0, 1)))
    for j, key in enumerate(MODES):
        delta = np.linalg.norm(z["motion"][:, j]-b["displacement"][:, j], axis=-1)
        seen = z["ok"][:, j]
        error = delta[seen]
        if len(error):
            print(key, len(error), "mean, median, p95", np.round([error.mean(), *np.percentile(error, [50, 95])], 3))


def read(root):
    out = root/"feedback/spectrum"
    with np.load(out/"training.npz", allow_pickle=False) as f:
        if str(f["protocol"]) != plan(out)[0] or str(f["reader"]) != sha(__file__):
            raise ValueError("Unrecognized data file")
        b = {k[2:]: f[k] for k in f if k.startswith("b_")}
        camera = {k[2:]: f[k] for k in f if k.startswith("z_")}
    if set(b["split"]) != {"train"} or len(b["task"]) != 1020:
        raise ValueError("Only the full training set is eligible")
    return b, camera


def main(root, partial):
    b, z, digest = gather(root, not partial)
    audit(b, z)
    if not partial:
        folder = root/"feedback/spectrum"
        with (folder/"training.npz").open("xb") as writer:
            np.savez_compressed(writer, protocol=digest, reader=sha(__file__),
                                **{"b_"+k: v for k, v in b.items()}, **{"z_"+k: v for k, v in z.items()})
        check, camera = read(root)
        for src, dst in ((b, check), (z, camera)):
            for k in src:
                np.testing.assert_array_equal(src[k], dst[k])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    main(args.root, args.partial)
