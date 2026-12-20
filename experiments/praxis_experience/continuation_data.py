"""Separate observations available at tick nine from continuation labels.

The evaluator tracks the object nearest the original planned pinch path,
independently of any correction. The controller identifies its own color
using only the exterior image and projected hand path. All methods see the
same candidate commands. The imagined future belongs to the original proposal.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from color_evidence import describe, TRACK_TIMES, FIELDS, PROFILES
from image_tracks import project
from loop_plan import NEW_TASKS
from partial_execution import (CUT, END, H, GRID, CELLS, freeze, schedule_after, sha)
from response_data import hand_position, select_object, PINCH, stack

IMAGES = (0, 3, 9)
IMAGINED = (3, 9, 15)
COLORS = ("red", "green", "blue")
INPUTS = ("hand", "cmd", "now", "past", "dream", "request", "finger", "motion", "pinch")


def visible(p):
    """Permit only observed history, executed commands, proposals and derived features."""
    return {k: p[k] for k in INPUTS}


def features(hand, cmd, seen, dream):
    if (hand.shape != (CUT+1, 8) or cmd.shape != (END, 13) or
            seen.shape != (3, 2, 3, 8) or dream.shape != (3, 2, 3, 8)):
        raise ValueError("Incorrect observation or plan boundary")
    if not all(np.isfinite(x).all() for x in (hand, cmd, seen, dream)):
        raise ValueError("Missing measurements")
    pinch = hand[:, :3]+PINCH*Rotation.from_quat(hand[:, 3:7], scalar_first=True).as_matrix()[:, :, 2]
    np.testing.assert_allclose(pinch[-1], hand_position(hand[-1]))
    arm, grip = schedule_after(cmd[CUT:])
    tip = arm[..., :3].astype(float)+PINCH*arm[..., [5, 8, 11]].astype(float)
    intended = cmd[:CUT, :3].astype(float)+PINCH*cmd[:CUT, [5, 8, 11]].astype(float)
    screen = project(np.vstack((pinch[-1], tip[0])))
    distance = np.linalg.norm(seen[-1, 0, None, :, 1:3]-screen[:, None], axis=-1).min(0)
    color = int(np.argmin(np.where(seen[-1, 0, :, 0] > 0., distance, np.inf)))
    # If nothing is visible, supply no track. Each image is associated by
    # the color chosen in the final observed frame.
    ok = bool(seen[-1, 0, color, 0])
    pixels = seen[:, :, color].copy()*ok
    future = dream[:, :, color].copy()*ok
    return dict(hand=hand, cmd=cmd.astype(float), now=pixels[-1], past=pixels[:-1], dream=future,
                request=1000.*(tip-pinch[-1]), finger=np.clip(grip, 0., 1.),
                motion=1000.*(intended-pinch[:-1]), pinch=pinch), COLORS[color] if ok else ""


def identifiers(pre, names, prompt, xyz):
    start = pre["pinch"][-1]
    i = select_object(start, start+pre["request"][0]/1000., xyz)
    ranks = [prompt.lower().find(n.split("_")[0]) for n in names]
    j = int(np.argmin([k if k >= 0 else 99999 for k in ranks]))
    known = bool(max(ranks) >= 0 or len(names) == 1)
    return i, j if known else i, known


def base(info, names, prompt, poses, cmd, seen, dreamed, history, call, cell, group):
    pre, color = features(poses, cmd, seen, dreamed)
    assert history.shape == (END+1, len(names), 3)
    i, j, known = identifiers(pre, names, prompt, history[CUT])
    return dict(**pre, task=info["task"], scene=info["scene"], split=group, call=call, cell=cell,
                job=str(info["job"]), color=color, body=names[i], target=names[j] if known else "",
                tracked=(color == names[i].split("_")[0] or (names[i] == "button" and color == "red")),
                nominal=(history[END, i]-history[CUT, i])*1000.,
                past_object=(history[CUT, i]-history[0, i])*1000.), (i, j)


def from_tape(src, colors):
    with np.load(src, allow_pickle=False) as f, np.load(colors, allow_pickle=False) as c:
        x = dict(f)
        info = json.loads(str(x["info"]))
        assert info["passed"] and info["maximum_error"] == 0. and info["digest"] == str(x["original_sha"])
        names = [n for n in info["names"] if n != "board"]
        np.testing.assert_array_equal(c["times"], TRACK_TIMES)
        np.testing.assert_array_equal(c["fields"], FIELDS)
        np.testing.assert_array_equal(c["profiles"], PROFILES)
        index = np.where(x["length"] > max(TRACK_TIMES))[0]
        np.testing.assert_array_equal(c["call"], index)
        np.testing.assert_array_equal(c["sampler"], x["seed"][index])
        obs = c["obs"][:, [TRACK_TIMES.index(k) for k in IMAGES], 0].astype(float)
        pred = c["pred"][:, [TRACK_TIMES.index(k) for k in IMAGINED], 0].astype(float)
        for row, k in enumerate(index):
            if x["length"][k] < END:
                continue
            t = int(x["start"][k])
            pre = slice(t, t+CUT+1)
            plan = slice(t, t+END)
            hand = np.column_stack((x["hand"][pre], x["finger"][pre])).astype(float)
            cmd = np.column_stack((x["pose"][plan], x["grip"][plan]))
            xyz = x["object_xyz"][t:t+END+1, :len(names)].astype(float)
            subset, body = base(info, names, str(x["prompt"]), hand, cmd, obs[row], pred[row],
                                xyz, int(k), 0, info["split"])
            yield subset, body, names, t+CUT, xyz


def from_cross(src, expected):
    with np.load(src, allow_pickle=False) as f:
        info = json.loads(str(f["metadata"]))
        assert info["protocol"] == expected and info["offset"] in (69, 93)
        names = list(map(str, f["objects"]))
        group = "held" if info["task"] in NEW_TASKS else "source"
        frames, readings = list(f["frames"]), list(f["readings"])
        current = describe(f["initial_camera"])[0]
        obs = f["observed"][:, [readings.index(t) for t in IMAGES[1:]]]
        dream = f["imagined"][:, [frames.index(t) for t in IMAGINED]]
        for cell in CELLS:
            pre = np.column_stack((f["hand"][cell, :CUT+1], f["grip"][cell, :CUT+1])).astype(float)
            cmd = f["commands"][cell, :END]
            xyz = f["positions"][cell, :END+1].astype(float)
            seen = np.stack([current]+[describe(u)[0] for u in obs[cell]]).astype(float)
            pred = np.stack([describe(u)[0] for u in dream[cell]]).astype(float)
            subset, body = base(info, names, info["prompt"], pre, cmd, seen, pred,
                                xyz, info["call"], cell, group)
            yield subset, body, names, info["offset"]+CUT, xyz


def append_labels(rows, outcome, source, plan):
    with np.load(outcome, allow_pickle=False) as f:
        assert str(f["protocol"]) == plan and str(f["source"]) == sha(source) and bool(f["verified"])
        np.testing.assert_array_equal(f["actions"], GRID)
        verified = dict(f)
    assert len(rows) == len(verified["call"])
    for n, (p, (i, j), names, t, xyz) in enumerate(rows):
        np.testing.assert_array_equal(verified["objects"], names)
        for k in ("task", "scene"):
            assert p[k] == verified[k].item()
        for k in ("call", "cell"):
            assert p[k] == verified[k][n]
        assert verified["tick"][n] == t
        obs = verified["positions"][n]
        np.testing.assert_array_equal(obs[0], xyz[CUT:])
        np.testing.assert_array_equal(obs[:, 0], np.broadcast_to(xyz[CUT], obs[:, 0].shape))
        event = verified["events"][n]
        contact = verified["contacts"][n, :, :, i]
        stop = np.where(event[:, :, 0].any(1), event[:, :, 0].argmax(1), H)
        delta = (obs-obs[:, :1])*1000.
        final = delta[:, -1, i]
        np.testing.assert_array_equal(final[0], p["nominal"])
        yield dict(**p, displacement=final, instructed=delta[:, -1, j], early=delta[:, 6, i],
                   terminal=delta[np.arange(len(GRID)), stop, i], flags=event.any(1),
                   contact=contact, stopped=stop, replay_job=str(verified["job"]))


def records(root, out, kind, unmodified=False):
    protocol, sampling = freeze(out/"generation")
    source = root/("tapes" if kind == "archive" else "cross")
    files = sorted(source.glob("*.npz"))
    if not files:
        raise ValueError("No original samples")
    for src in files:
        rows = list(from_tape(src, root/"colors"/src.name) if kind == "archive" else from_cross(src, sampling))
        if unmodified:
            yield from (r[0] for r in rows)
        else:
            yield from append_labels(rows, root/("continuation-"+kind)/src.name, src, protocol)


def check(p, archive):
    keys = ("task", "scene", "call", "cell")
    if archive:
        n = {k: int(np.sum(p["split"] == k)) for k in np.unique(p["split"])}
        if n != {"pilot": 120, "train": 1020, "eval": 251}:
            raise ValueError("Incomplete archive")
    else:
        held = set((t, s, a, c) for t in NEW_TASKS for s in (4012, 4013, 4016)
                   for a in (3, 4) for c in CELLS)
        actual = {r for r in zip(*(p[k] for k in keys), strict=True) if r[0] in NEW_TASKS}
        if held != actual:
            raise ValueError("Incomplete held suite")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("kind", choices=("archive", "cross"))
    ap.add_argument("--unmodified", action="store_true")
    ap.add_argument("--allow-partial", action="store_true")
    a = ap.parse_args()
    p = stack(records(a.root, a.output.parent, a.kind, a.unmodified))
    if not a.allow_partial:
        check(p, a.kind == "archive")
    np.savez_compressed(a.output, **p)
    print(a.output, len(p["task"]), sorted(set(p["task"])), flush=True)
