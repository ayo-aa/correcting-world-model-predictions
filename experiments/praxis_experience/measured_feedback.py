"""Create camera-derived labels for one real or modified continuation per trial.

A track is chosen from the observed step-nine image and original proposal.
Both boundaries of the displacement are measured by the same renderer.
Evaluation coordinates never reach the learner. In a partial audit, missing
episodes stay separate from rejected tracks in otherwise available episodes.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from continuation_data import check, sha
from continuation_sensors import protocol
from partial_execution import GRID, CUT
from recorded_motion import preparation
from response_data import subset
from sensor_geometry import position
import sensor_pairs as sp

KEYS = ("task", "scene", "call", "cell", "split")
OUTPUTS = ("motion", "ok", "observed", "start", "ready", "selected", "sensor")


def track(first, selected, hand, frames):
    """Measure 25 possible displacements. An unavailable reading carries a mask."""
    n = len(first["hand"])
    if hand.shape != (n, 26, 8) or frames.shape != (n, 26, 2, 3, 8):
        raise ValueError("Expected one starting measurement and 25 endpoints")
    np.testing.assert_array_equal(hand[:, 0], first["hand"])
    at_start = position(first["hand"], first["now"])
    rendered = position(hand, sp.pick(frames, selected))
    ok = rendered["valid"][:, 1:] & rendered["valid"][:, :1]
    delta = 1000.*(rendered["point"][:, 1:]-rendered["point"][:, :1])
    same = at_start["valid"] & rendered["valid"][:, 0]
    drift = 1000.*np.linalg.norm(at_start["point"]-rendered["point"][:, 0], axis=-1)
    out = dict(motion=np.where(ok[..., None], delta, 0.), ok=ok,
               observed=same, start=np.where(same, drift, 0.), ready=rendered["valid"][:, 0],
               selected=selected, sensor=hand[:, 1:].copy())
    if not all(np.isfinite(z).all() for z in out.values()):
        raise ValueError("Invalid measurements")
    return out


def load_episode(src, f, file, spec, base, root):
    ref = root/"continuation-archive"/file
    recording = root/"tapes"/file
    if str(f["protocol"]) != spec or str(f["reference"]) != sha(ref) or str(f["source"]) != sha(recording):
        raise ValueError("The camera file is unrelated to the replay")
    np.testing.assert_array_equal(f["actions"], GRID)
    np.testing.assert_array_equal(f["call"], src["call"])
    for k in ("task", "scene"):
        np.testing.assert_array_equal(src[k], f[k])
    with np.load(ref, allow_pickle=False) as r, np.load(recording, allow_pickle=False) as tape:
        assert bool(r["verified"]) and str(r["protocol"]) == base and str(r["source"]) == str(f["source"])
        for k in ("call", "tick", "actions"):
            np.testing.assert_array_equal(r[k], f[k])
        np.testing.assert_array_equal(tape["start"][f["call"]]+CUT, f["tick"])
        np.testing.assert_array_equal(r["outcome"][:, :, -1], f["sensor"][:, 1:, :][:, :, [0, 1, 2, 7]])
    v, i = sp.visible(preparation(src), src["all_now"], src["all_forecast"], "spatial")
    out = track(v, i, f["sensor"], f["camera"][:, :, 0])
    return dict(**out, **{k: src[k] for k in KEYS}, job=np.repeat(f["job"], len(i)))


def source(root):
    with np.load(root/"continued/archive.npz", allow_pickle=False) as arc:
        p = dict(arc)
    check(p, True)
    with np.load(root/"feedback/source-images.npz", allow_pickle=False) as images:
        for k in KEYS[:-1]:
            np.testing.assert_array_equal(images[k], p[k])
        p.update(images)
    return p


def gather(root, out, require_train=True):
    spec, base = protocol(out)
    archive = source(root)
    files = sorted((root/"sensors").glob("*.npz"))
    indices = {}
    keys = [f"{t}-{i}.npz" for t, i in zip(archive["task"], archive["scene"], strict=True)]
    for j, k in enumerate(keys):
        indices.setdefault(k, []).append(j)
    enabled = np.isin(keys, [p.name for p in files])
    if require_train and not enabled[archive["split"] == "train"].all():
        raise ValueError("Training episodes are still missing")
    if not files or any(f.name not in indices for f in files):
        raise ValueError("Unknown sensor recordings")
    batches = []
    for p in files:
        s = subset(archive, indices[p.name])
        with np.load(p, allow_pickle=False) as f:
            batches.append(load_episode(s, f, p.name, spec, base, root))
    z = {k: np.concatenate([s[k] for s in batches]) for k in batches[0]}
    q = subset(archive, enabled)
    for k in KEYS:
        np.testing.assert_array_equal(q[k], z[k])
    return q, z


def audit(q, z):
    """Use true object measurements to quantify camera error separately."""
    for group in ("pilot", "train", "eval"):
        sel = q["split"] == group
        if not sel.any():
            continue
        observed = sel & z["observed"]
        drift = z["start"][observed]
        same = sp.name(z["selected"]) == np.char.partition(q["body"], "_")[:, 0]
        print(group, "starts", sel.sum(), "matches", same[sel].sum(), "comparable", len(drift),
              "drift mean/p95/max", np.round([drift.mean(), np.percentile(drift, 95), drift.max()], 4))
        distance = np.linalg.norm(z["motion"]-q["displacement"], axis=-1)
        for name, lo, hi in (("original", 0, 1), ("changed", 1, 25), ("open", 13, 19), ("closed", 19, 25)):
            d = distance[sel, lo:hi]
            valid = z["ok"][sel, lo:hi]
            error = d[valid]
            if len(error):
                print(name, len(error), d.size, "mean, median, p95, >20 mm",
                      np.round([error.mean(), *np.percentile(error, [50, 95])], 4), int((error > 20.).sum()))


def read(root, ref):
    path = root/"feedback/camera/train.npz"
    with np.load(path, allow_pickle=False) as f:
        if str(f["spec"]) != protocol(path.parent)[0]:
            raise ValueError("Unrecognized measurement settings")
        for k in KEYS:
            np.testing.assert_array_equal(f[k], ref[k])
        if set(ref["split"]) != {"train"}:
            raise ValueError("Only the training file supplies camera supervision")
        return {k: f[k] for k in OUTPUTS}


def main(root, partial):
    out = root/"feedback/camera"
    q, z = gather(root, out, not partial)
    audit(q, z)
    if not partial:
        data = subset(z, z["split"] == "train")
        with (out/"train.npz").open("xb") as stream:
            np.savez_compressed(stream, **data, spec=protocol(out)[0])
        print("Saved", len(data["scene"]), "training decisions")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--partial", action="store_true")
    args = ap.parse_args()
    main(args.root, args.partial)
