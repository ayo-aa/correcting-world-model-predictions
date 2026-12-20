"""Extract natural training movements from the original 88 H100 episodes.

Read camera tracks and hand poses at both boundaries of overlapping windows.
Choose a track using the first frame and proposed path. The learner sees only
that track and the measured hand. True object coordinates, body names and the
outcome of a different action stay in the evaluation and oracle comparisons.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from color_evidence import TRACK_TIMES, PROFILES, FIELDS
from continuation_data import COLORS, sha
from image_tracks import project
from partial_execution import H, CUT, END
from response_data import PINCH, select_object, hand_position
from sensor_geometry import tracked_motion, fingers

BEGIN = (0, 3, 6)
PREDICTION = 6
OBSERVED = ("hand", "now", "forecast", "request", "finger")


def proposal(hand, command):
    if command.shape != (H, 13):
        raise ValueError("Use a complete 12-command proposal")
    tip = hand_position(hand)
    xyz = command[:, :3].astype(float)+PINCH*command[:, [5, 8, 11]].astype(float)
    finger = np.clip(command[:, 12].astype(float), 0., 1.)
    return xyz, (xyz-tip)*1000., finger


def identify(hand, xyz, colors):
    points = project(np.vstack([hand_position(hand), xyz]))
    xyz_pixel = colors[0, :, 1:3]
    dist = np.linalg.norm(xyz_pixel[None]-points[:, None], axis=-1).min(axis=0)
    visible = colors[0, :, 0] > 0.
    return int(np.argmin(np.where(visible, dist, np.inf))) if visible.any() else -1


def permitted(p):
    return {k: p[k] for k in OBSERVED}


def preparation(x):
    return dict(hand=x["hand"][:, -1], now=x["now"], forecast=x["dream"][:, [1, 2]],
                request=x["request"], finger=x["finger"])


def example(hand, cmd, now, imagined):
    """All input data end at the decision or belong to the original plan."""
    xyz, req, grip = proposal(hand, cmd)
    ix = identify(hand, xyz, now)
    ok = ix >= 0
    observed = now[:, ix]*ok
    forecast = imagined[:, :, ix]*ok
    return (dict(hand=hand, now=observed.astype(float), forecast=forecast.astype(float),
                 request=req[None], finger=grip[None]), ix, xyz)


def windows(source, images):
    with np.load(source, allow_pickle=False) as a, np.load(images, allow_pickle=False) as b:
        meta = json.loads(str(a["info"]))
        assert meta["passed"] and meta["maximum_error"] == 0. and meta["digest"] == str(a["original_sha"])
        names = [z for z in meta["names"] if z != "board"]
        for key, expected in (("times", TRACK_TIMES), ("profiles", PROFILES), ("fields", FIELDS)):
            np.testing.assert_array_equal(b[key], expected)
        x = dict(a)
        read = b["obs"][:, :, 0]
        video = b["pred"][:, :, 0]
        calls = b["call"]
        np.testing.assert_array_equal(b["sampler"], a["seed"][calls])
    for i, k in enumerate(calls):
        if x["length"][k] < END:
            continue
        base = int(x["start"][k])
        for start in BEGIN:
            j, l, f = (TRACK_TIMES.index(t) for t in (start, start+H, start+PREDICTION))
            t = base+start
            hand = np.column_stack((x["hand"][[t, t+H]], x["finger"][[t, t+H]])).astype(float)
            cmd = np.column_stack((x["pose"][t:t+H], x["grip"][t:t+H]))
            a, ix, xyz = example(hand[0], cmd, read[i, j], video[i, [j, f]])
            idx = select_object(hand_position(hand[0]), xyz, x["object_xyz"][t, :len(names)])
            points = x["object_xyz"][[t, t+H], idx].astype(float)
            color = COLORS[ix] if ix >= 0 else ""
            yield dict(**a, after=read[i, l, :, ix].astype(float)*(ix >= 0), end=hand[1],
                       all_now=read[i, j], all_after=read[i, l], all_forecast=video[i, [j, f]],
                       truth=(points[1]-points[0])*1000., initial=points[0], color=color, body=names[idx],
                       tracked=color == names[idx].split("_")[0], scene=meta["scene"], task=meta["task"],
                       call=k, split=meta["split"], step=start, job=meta["job"])


def measured(first_hand, first_track, last_hand, last_track):
    hands = np.stack((first_hand, last_hand), axis=-2)
    cameras = np.stack((first_track, last_track), axis=-3)
    return tracked_motion(hands, cameras)


def chronicle(p):
    return measured(p["hand"], p["now"], p["end"], p["after"])


def unique(p):
    return list(zip(p["task"], p["scene"], p["call"], strict=True))


def verify(p, ref):
    for time in BEGIN:
        mask = p["step"] == time
        q = {k: v[mask] for k, v in p.items()}
        if unique(q) != unique(ref):
            raise ValueError("Unmatched decisions")
        for name in ("split", "job"):
            np.testing.assert_array_equal(q[name], ref[name])
        np.testing.assert_array_equal(q["hand"], ref["hand"][:, time])
        np.testing.assert_allclose(fingers(q["hand"]), ref["pinch"][:, time])
        np.testing.assert_array_equal(q["finger"][:, 0], np.clip(ref["cmd"][:, time:time+H, 12], 0., 1.))
    if len(set(unique(ref))) != len(ref["task"]) or len(p["task"]) != 3*1391:
        raise ValueError("Incomplete recorded windows")


def gather(root, dest):
    from continuation_data import check
    with np.load(root/"continued/archive.npz", allow_pickle=False) as f:
        ref = dict(f)
    check(ref, True)
    files = sorted((root/"tapes").glob("*.npz"))
    if len(files) != 88:
        raise ValueError("Need all 88 original trajectories")
    rows = [row for src in files for row in windows(src, root/"colors"/src.name)]
    p = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
    verify(p, ref)
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest/"recordings.npz", **p)
    motion, keep = chronicle(p)
    if not np.isfinite(motion).all():
        raise ValueError("A sensor measurement is missing")
    for split in np.unique(p["split"]):
        ids = p["split"] == split
        print(split, "windows", ids.sum(), "paired camera measurements", (ids & keep).sum())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    gather(args.root, args.out)
