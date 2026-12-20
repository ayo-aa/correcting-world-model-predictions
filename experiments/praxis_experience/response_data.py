"""Organize H100 and CPU Praxis trials around a shared set of action changes.

Every trial has one proposal, five possible follow-up probes and 24 test
movements. The predictor receives the current hand reading, current cameras,
the action proposal and selected imagined frames. Current object coordinates
serve only to define which body is scored. The standard feedback comes from
the hand alone. A separate simulator-assisted comparison observes object motion.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from contact_sweep import GRID, GRIPS, NAMES, H, SAMPLES, sha
from cross_contact import PROPOSALS, design as freeze_contacts
from loop_plan import NEW_TASKS, ORIGINS
from replay import thumbnail

MOVES = ((0, 0), (1, 0), (2, 0), (3, 0), (0, 7), (0, 8))
TEST = tuple((g, m) for g in range(4) for m in range(1, 7))
TRIALS = MOVES + TEST
SELECT = np.array([GRID.index(k) for k in TRIALS])
GRIP = np.array([k[0] for k in TRIALS])
SWEEP = np.array([k[1] for k in TRIALS])
LABELS = ("original", "floor", "open", "closed", "early", "late")
DIRECTIONS = np.repeat(np.eye(3), 2, axis=0)*np.tile([[1.], [-1.]], (3, 1))
PINCH = .1558
Q = len(MOVES)
TEST_ONLY = slice(Q, None)
FEEDBACK = np.arange(Q)
AXIS = np.arange(Q, len(TRIALS)).reshape(len(GRIPS), len(DIRECTIONS))


def hand_position(palm):
    assert palm.shape == (8,) and np.isfinite(palm).all()
    return palm[:3]+PINCH*Rotation.from_quat(palm[3:7], scalar_first=True).as_matrix()[:, 2]


def requested(cmd):
    """Return the first 12 requested positions and finger settings for every intervention."""
    if cmd.ndim != 2 or cmd.shape[1] != 13 or len(cmd) < H+2:
        raise ValueError("Incomplete proposal")
    t = np.arange(H)
    a = np.clip(t/6., 0., 1.)
    ramp = 10*a**3-15*a**4+6*a**5
    d = np.round(2*ramp).astype(int)
    ix = np.broadcast_to(t, (len(TRIALS), H)).copy()
    ix[SWEEP == 7] += d
    ix[SWEEP == 8] -= d
    poses = cmd[ix]
    xyz = poses[..., :3]+PINCH*poses[..., [5, 8, 11]]
    xyz[Q:] += .012*np.tile(DIRECTIONS, (4, 1))[:, None, :]*ramp[None, :, None]
    finger = cmd[:H, 12]
    g = np.stack((finger, np.maximum(finger, finger[0]), np.zeros(H), np.ones(H)))
    return xyz, np.clip(g[GRIP], 0., 1.)


def select_object(start, base, objects):
    """Use the center closest to the original intended pinch path at the start.

    Only the evaluator chooses an object. The mapping is constant across
    counterfactual movements and across all methods for this one proposal.
    """
    p = np.vstack((start[None], base))
    distances = np.linalg.norm(p[:, None]-objects[None], axis=2).min(0)
    return int(np.argmin(distances))


def inputs(palm, cmd, current, dream):
    assert current.shape == (14, 52, 3) and dream.shape == (3, 14, 52, 3)
    assert np.isfinite(cmd).all()
    start = hand_position(palm)
    xyz, finger = requested(cmd.astype(float))
    shift = 1000.*(xyz-start)
    return dict(palm=palm, now=current, dream=dream, command=cmd[:H], request=shift, grip=finger)


def make_trial(ids, pre, obj0, outcome, hand, pad, flags, names, prompt):
    start = hand_position(pre["palm"])
    body = select_object(start, start+pre["request"][0]*.001, obj0)
    # Retain an instruction-based reference wherever the prompt specifies
    # a unique first color or a single object is available.
    ranks = [prompt.lower().find(n.split("_")[0]) for n in names]
    instructed = 0 if len(names) == 1 else int(np.argmin([r if r >= 0 else 10**5 for r in ranks]))
    if len(names) > 1 and all(v < 0 for v in ranks):
        instructed = -1
    effect = (outcome[SELECT].astype(float)-obj0[None, None])*1000.
    y = effect[:, :, body]
    other = effect[:, :, instructed if instructed >= 0 else body]
    assert y.shape == (len(TRIALS), 2, 3)
    # Outcomes remain separate from predictor inputs. The first two components
    # are the observed finger closures at 0.4 and 0.8 seconds.
    sensor = hand[SELECT].astype(float)
    assert sensor.shape == (len(TRIALS), 2, 4)
    contact = pad[SELECT, :, body]
    assert contact.shape == (len(TRIALS), H+1) and np.all(contact[:, 0] == contact[0, 0])
    s = np.moveaxis(sensor, -1, 1)
    assert np.isfinite(sensor).all() and np.isfinite(effect).all()
    return dict(**ids, **pre, displacement=y, instructed=other, sensor=s[:, 3],
                hand_xyz=s[:, :3].transpose(0, 2, 1), pad=contact,
                body=names[body], target=names[instructed] if instructed >= 0 else "",
                any_failure=flags[SELECT], same_target=(body == instructed or instructed < 0))


def check_file(group):
    for key, data in (("modes", GRIPS), ("actions", NAMES), ("grid", GRID), ("steps", SAMPLES)):
        np.testing.assert_array_equal(group[key], data)
    assert bool(group["verified"])


def archive_trials(root):
    for src in sorted((root/"audit").glob("*.npz")):
        with (np.load(src, allow_pickle=False) as a, np.load(root/"contacts"/src.name, allow_pickle=False) as c,
              np.load(root/"tapes"/src.name, allow_pickle=False) as tape):
            meta = json.loads(str(a["metadata"]))
            check_file(c)
            assert meta["digest"] == str(c["original"]) == str(tape["original_sha"])
            assert str(c["source"]) == sha(root/"tapes"/src.name)
            np.testing.assert_array_equal(a["horizons"], [3, 6, 12, 18])
            np.testing.assert_array_equal(a["call"], c["call"])
            np.testing.assert_array_equal(a["tick"], c["tick"])
            names = list(map(str, c["objects"]))
            assert names == meta["names"][:len(names)]
            ids = dict(task=meta["task"], scene=int(meta["scene"]), split=meta["split"],
                       job=meta["job"], cell=0)
            data = {k: c[k] for k in ("positions", "hand", "contacts", "flags")}
            for j, t in enumerate(c["tick"]):
                ident = dict(**ids, call=int(a["call"][j]))
                # Align the forecast at 3, 9 and 12 ticks. Interpolate missing
                # thumbnails between their two nearest stored instants.
                v = a["imagined"][j].astype(float)
                dream = np.stack([v[0], (v[1]+v[2])/2., v[2]])
                cmd = a["commands"][j]
                anchor = a["hand0"][j].astype(float)
                pre = inputs(anchor, cmd, a["start"][j], dream)
                obj0 = tape["object_xyz"][t, :len(names)].astype(float)
                np.testing.assert_allclose(anchor[:7], tape["hand"][t], atol=1.e-6, rtol=0.)
                np.testing.assert_allclose(anchor[7], tape["finger"][t], atol=1.e-6, rtol=0.)
                np.testing.assert_allclose(cmd[:H+2, :12], tape["pose"][t:t+H+2], atol=1.e-6, rtol=0.)
                np.testing.assert_array_equal(data["positions"][j, 0],
                          tape["object_xyz"][t+np.array(SAMPLES), :len(names)].astype("f4"))
                yield make_trial(ident, pre, obj0, *(v[j] for v in data.values()), names, str(tape["prompt"]))

def new_trials(root, protocol_dir):
    protocol, sampling = freeze_contacts(protocol_dir)
    for path in sorted((root/"cross-contact").glob("*.npz")):
        raw = root/"cross"/path.name
        with np.load(raw, allow_pickle=False) as a, np.load(path, allow_pickle=False) as c:
            meta = json.loads(str(a["metadata"]))
            check_file(c)
            assert str(c["protocol"]) == protocol and meta["protocol"] == sampling
            assert str(c["reference"]) == meta["initial"] and str(c["source"]) == sha(raw)
            np.testing.assert_array_equal(c["cells"], PROPOSALS)
            np.testing.assert_array_equal(c["objects"], a["objects"])
            np.testing.assert_array_equal(a["frames"], [3, 9, 15, 21])
            names = list(map(str, c["objects"]))
            task = meta["task"]
            assert task in ORIGINS + NEW_TASKS
            group = "held" if task in NEW_TASKS else "source"
            data = {k: c[k] for k in ("positions", "hand", "contacts", "flags")}
            images = a["imagined"]
            current = thumbnail(a["initial_camera"])
            for j in PROPOSALS:
                ids = dict(task=task, scene=int(meta["scene"]), split=group, call=int(meta["call"]),
                           job=str(meta["job"]), cell=j)
                v = np.stack([thumbnail(img) for img in images[j, :3]]).astype(float)
                dream = np.stack([v[0], v[1], (v[1]+v[2])/2.])
                anchor = np.r_[a["hand"][j, 0], a["grip"][j, 0]].astype(float)
                pre = inputs(anchor, a["commands"][j], current, dream)
                obj0 = a["positions"][j, 0].astype(float)
                np.testing.assert_array_equal(data["positions"][j, 0],
                                              a["positions"][j, list(SAMPLES)].astype("f4"))
                yield make_trial(ids, pre, obj0, *(v[j] for v in data.values()), names, meta["prompt"])


def stack(rows):
    records = list(rows)
    if not records:
        raise ValueError("No trials")
    ids = {(r["task"], r["scene"], r["call"], r["cell"]) for r in records}
    assert len(records) == len(ids)
    return {k: np.stack([r[k] for r in records]) for k in records[0]}


def subset(panel, ids):
    return {k: x[ids] for k, x in panel.items()}
