"""Identify a visible object and prepare a strictly prospective prediction input.

The camera at the wrist moves with the measured hand. The two rays define
a 3D location and a distance from the planned path. Neither object identity
nor true 3D measurements enter this choice. Missing stereo positions use
the original screen-space rule or an explicit missing flag.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from color_evidence import describe, TRACK_TIMES
from continuation_data import COLORS, check
from image_tracks import project
from partial_execution import CUT
from recorded_motion import PREDICTION, permitted, preparation, unique
from sensor_geometry import position, fingers

MODES = ("screen", "spatial")


def select(hand, request, images, method):
    """Use only the current observations and the unmodified requested path."""
    n = len(hand)
    if method not in MODES or images.shape != (n, 2, len(COLORS), 8) or hand.shape != (n, 8):
        raise ValueError("Unexpected camera or hand input")
    tip = fingers(hand)
    path = np.concatenate((tip[:, None], tip[:, None]+request[:, 0]/1000.), axis=1)
    screen = project(path)
    xy = images[:, 0, :, 1:3]
    distances = np.linalg.norm(screen[:, :, None]-xy[:, None], axis=-1).min(axis=1)
    seen = images[:, 0, :, 0] > 0.
    choice = np.where(seen, distances, np.inf).argmin(-1)
    chosen = np.where(seen.any(-1), choice, -1)
    if method == "screen":
        return chosen
    both = np.broadcast_to(hand[:, None], (n, len(COLORS), 8))
    z = position(both, images.transpose(0, 2, 1, 3))
    gap = np.linalg.norm(z["point"][:, :, None]-path[:, None], axis=-1).min(axis=-1)
    best = np.where(z["valid"], gap, np.inf).argmin(axis=-1)
    return np.where(z["valid"].any(-1), best, chosen)


def pick(rows, index):
    """The color dimension precedes the last feature dimension."""
    if rows.shape[-2:] != (len(COLORS), 8) or index.shape != (len(rows),):
        raise ValueError("Expected one color per unclipped input")
    if np.any(index >= len(COLORS)) or np.any(index < -1):
        raise ValueError("Unknown color")
    a = np.moveaxis(rows, -2, 1)[np.arange(len(index)), index].astype(float)
    a[index < 0] = 0.
    return a


def visible(a, now, forecast, method):
    selected = select(a["hand"], a["request"], now, method)
    view = dict(hand=a["hand"], request=a["request"], finger=a["finger"],
                now=pick(now, selected), forecast=pick(forecast, selected))
    if method == "screen":
        for k in ("now", "forecast"):
            np.testing.assert_array_equal(view[k], a[k])
    return view, selected


def labels(x, method):
    v, selected = visible(permitted(x), x["all_now"], x["all_forecast"], method)
    after = pick(x["all_after"], selected)
    if method == "screen":
        np.testing.assert_array_equal(x["after"], after)
    return v, selected, after


def name(index):
    return np.array([COLORS[i] if i >= 0 else "" for i in index])


def colors(root, held):
    if held:
        for p in sorted((root/"cross").glob("*.npz")):
            with np.load(p, allow_pickle=False) as f:
                meta = json.loads(str(f["metadata"]))
                t = list(f["readings"]).index(CUT)
                times = [list(f["frames"]).index(i) for i in (CUT, CUT+PREDICTION)]
                images = f["observed"][:4, t]
                forecasts = f["imagined"][:4, times]
                for cell in range(4):
                    key = (meta["task"], meta["scene"], meta["call"], cell)
                    pred = np.stack([describe(z)[0] for z in forecasts[cell]])
                    yield key, describe(images[cell])[0], pred
    else:
        t = TRACK_TIMES.index(CUT)
        times = [t, TRACK_TIMES.index(CUT+PREDICTION)]
        for p in sorted((root/"colors").glob("*.npz")):
            task, scene = p.stem.split("-")
            with np.load(p, allow_pickle=False) as f:
                obs = f["obs"][:, t, 0]
                video = f["pred"][:, times, 0]
                for call, x, y in zip(f["call"], obs, video, strict=True):
                    yield (task, int(scene), int(call), 0), x, y


def generate(root, out, phase):
    held = phase == "held"
    with np.load(root/"continued"/("cross.npz" if held else "archive.npz"), allow_pickle=False) as f:
        ref = dict(f)
    check(ref, not held)
    items = {k: (a, b) for k, a, b in colors(root, held)}
    keys = [(*k, c) for k, c in zip(unique(ref), ref["cell"], strict=True)]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate proposals")
    now, forecast = (np.stack(v) for v in zip(*(items[k] for k in keys), strict=True))
    current = preparation(ref)
    _, ix = visible(current, now, forecast, "screen")
    np.testing.assert_array_equal(name(ix), ref["color"])
    out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(out/(phase+"-images.npz"), all_now=now, all_forecast=forecast,
                        **{k: ref[k] for k in ("task", "scene", "call", "cell")})
    print("Validated", len(keys), "matched observation pairs")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("phase", choices=("source", "held"))
    a = ap.parse_args()
    generate(a.root, a.out, a.phase)
