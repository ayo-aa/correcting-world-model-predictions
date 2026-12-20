"""Learn how well Praxis proposals will match real images before execution.

One commanded movement and its realized images supply training experience.
In the separate CPU test, paired alternatives share either the imagined video
or the action noise. Always predict with the current cameras and proposal.
No current outcome, object coordinate, task name or success label enters the fit.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from sklearn.ensemble import ExtraTreesRegressor

from cross_score import PAIRS, verification, plan as generation
from cpu_factorial import FRAMES, split
from reliability_capture import TIMES, metrics, sha
from reliability_early import read
from response_data import PINCH, select_object
from loop_plan import ORIGINS, NEW_TASKS

TIMESTEPS = np.array(TIMES)-1
TREES = 128
SEED = 482712
INPUT = ("call", "palm", "commands", "now", "guess", "movement")
LABELS = ("loss", "post", "persistence")
DESIGN = ("state", "video", "command", "combined")
LEARNED = DESIGN+("energy", "geometry")
CONTROLS = ("motion", "travel", "hold", "constant")
MODES = LEARNED+CONTROLS


def concatenate(parts):
    tags = set(parts[0])
    if not all(set(p) == tags for p in parts):
        raise ValueError("Different sources of features")
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def source(root):
    parts = []
    for m, r in read(root):
        with np.load(root/"audit"/(m["name"]+".npz"), allow_pickle=False) as ref:
            n = len(r["call"])
            parts.append(dict(**{k: r[k] for k in ("call", "now", "guess", "movement")+LABELS},
                palm=ref["hand0"], commands=ref["commands"], task=np.repeat(m["task"], n),
                scene=np.repeat(m["scene"], n), split=np.repeat(m["split"], n)))
    d = concatenate(parts)
    if len(d["task"]) != 1393:
        raise ValueError("Expected all eligible H100 calls")
    return d


def state_features(x):
    if set(x) != set(INPUT):
        raise ValueError("Supply observed state and proposed movement only")
    n = len(x["call"])
    if (x["now"].shape != (n, 14, 52, 3) or x["guess"].shape != (n, 3, 14, 52, 3)
            or x["movement"].shape != (n, 3, 2) or x["commands"].shape != (n, 18, 13)
            or x["palm"].shape != (n, 8) or not all(np.isfinite(a).all() for a in x.values())):
        raise ValueError("Require a valid proposal")
    def view(a):
        return a.astype(float).reshape(n, -1, 14, 2, 26, 3)
    def stack(*values):
        return np.concatenate([a.reshape(n, -1) for a in values], axis=1)
    now = view(x["now"])
    guess = view(x["guess"])
    palm = x["palm"].astype(float)
    state = stack(palm, np.minimum(x["call"], 8), now.mean((2,4)), now.std((2,4)))
    dif = guess-now
    inc = np.diff(guess, axis=1, prepend=now)
    video = stack(x["movement"], dif.mean((2,4)), np.abs(dif).mean((2,4,5)),
                  np.square(dif).mean((2,4,5)), np.square(inc).mean((2,4,5)),
                  np.abs(dif).max((2,4,5)))
    rot = Rotation.from_quat(palm[:, 3:7], scalar_first=True).as_matrix()
    start = palm[:, :3]+PINCH*rot[:, :, 2]
    cmd = x["commands"].astype(float)[:, :max(TIMES)]
    pinch = cmd[:, :, :3]+PINCH*cmd[:, :, [5, 8, 11]]
    xyz = (pinch-start[:, None])*1000.
    wrist = (cmd[:, :, :3]-palm[:, None, :3])*1000.
    gripper = np.clip(cmd[:, :, 12], 0., 1.)
    orient = np.linalg.norm(cmd[:, :, 3:12]-rot.reshape(n, 1, 9), axis=2)
    norm = lambda z: np.linalg.norm(z, axis=-1)
    velocity = np.diff(xyz, axis=1, prepend=np.zeros_like(xyz[:, :1]))
    path = norm(velocity).cumsum(1)
    xg = gripper-palm[:, 7:8]
    def sample(z):
        return z[:, TIMESTEPS]
    command = stack(*(sample(a) for a in (xyz, wrist, gripper, xg, abs(xg), path,
                    norm(xyz), norm(wrist), orient)), norm(velocity).max(1),
                    norm(np.diff(velocity, axis=1)).mean(1), gripper.mean(1), gripper.std(1))
    arrays = dict(state=state, video=stack(state, video), command=stack(state, command),
                  combined=stack(state, command, video))
    return arrays, sample(path)


def permitted(d):
    return {k: d[k] for k in INPUT}


class Predict:
    def __init__(self, d):
        if (set(d["split"]) != {"train"} or set(d["task"]) != set(ORIGINS)
                or len(set(d["scene"])) != 32 or len(d["scene"]) != 1021):
            raise ValueError("Use only the 64 H100 training episodes")
        self.scenes = set(d["scene"])
        inputs, _ = state_features(permitted(d))
        n = len(d["task"])
        # Equalize training episodes within each source task.
        group = np.char.add(np.char.add(d["task"], "-"), d["scene"].astype(str))
        _, index, size = np.unique(group, return_inverse=True, return_counts=True)
        assert len(size) == 64
        self.mean = np.average(d["loss"], axis=0, weights=1./size[index])
        def fit(x, y):
            if y.shape != (n, 3, 2) or not np.isfinite(y).all():
                raise ValueError("Invalid visual training target")
            return ExtraTreesRegressor(n_estimators=TREES, max_features=.55, min_samples_leaf=4,
                random_state=SEED, n_jobs=1).fit(x, y.reshape(n, -1), sample_weight=1./size[index])
        self.models = {k: fit(inputs[k], d["loss"]) for k in DESIGN}
        self.models["energy"] = fit(inputs["command"], d["persistence"])
        # A second model estimates twice the inner product of imagined and observed changes.
        self.models["dot"] = fit(inputs["combined"], d["movement"]+d["persistence"]-d["loss"])

    def __call__(self, x):
        inputs, length = state_features(x)
        def apply(k, mode):
            return self.models[k].predict(inputs[mode]).reshape(-1, 3, 2)
        out = {k: apply(k, k) for k in DESIGN}
        out["energy"] = apply("energy", "command")
        out["geometry"] = np.maximum(0., x["movement"]+out["energy"]-apply("dot", "combined"))
        out["motion"] = x["movement"].copy()
        out["travel"] = np.repeat(length[..., None], 2, axis=-1)
        out["hold"] = np.zeros_like(out["motion"])
        out["constant"] = np.broadcast_to(self.mean, out["motion"].shape)
        if tuple(out) != MODES or not all(np.isfinite(a).all() for a in out.values()):
            raise ValueError("Invalid prediction")
        return out


def part(d, tag):
    return {k: a[d["split"] == tag] for k, a in d.items()}


def branch(path, audit, protocol):
    with np.load(path, allow_pickle=False) as f:
        d = dict(f)
    meta = json.loads(str(d["metadata"]))
    verification(d, meta, path, protocol)
    with np.load(audit/"stats"/path.name, allow_pickle=False) as f:
        if str(f["source"]) != sha(path):
            raise ValueError("Mismatch with the earlier counterfactual audit")
    if tuple(FRAMES[:3]) != TIMES:
        raise ValueError("Unexpected forecast time")
    for a, b in PAIRS["action"]+PAIRS["repeat"]:
        np.testing.assert_array_equal(d["latent_hash"][a], d["latent_hash"][b])
        np.testing.assert_array_equal(d["imagined"][a], d["imagined"][b])
    for k in ("observed", "commands", "positions", "grip", "hand", "success"):
        np.testing.assert_array_equal(d[k][0], d[k][4])
    videos = [metrics(d["initial_camera"], p[:3], y[:6:2], y[1:6:2])
              for p, y in zip(d["imagined"], d["observed"], strict=True)]
    x = {k: np.stack([v[k] for v in videos]) for k in ("now", "guess", "movement")+LABELS}
    x.update(palm=np.column_stack([d["hand"][:, 0], d["grip"][:, 0]]),
             commands=d["commands"][:, :18])
    for k in ("task", "scene", "call"):
        x[k] = np.repeat(meta[k], 5)
    x["split"] = np.repeat("held" if meta["task"] in NEW_TASKS else "source", 5)
    # The following physical measurements stay with the evaluator.
    pinch = d["pinch"]
    tip = d["commands"][0, :15].astype(float)
    tip = tip[:, :3]+PINCH*tip[:, [5, 8, 11]]
    index = select_object(pinch[0, 0], tip, d["positions"][0, 0])
    obj = d["positions"][:, :, index]
    x["object_delta"] = (obj[:, max(TIMES)]-obj[:, 0])*1000.
    x["pinch_delta"] = (pinch[:, max(TIMES)]-pinch[:, 0])*1000.
    x["success_final"] = d["success"][:, -1].astype(float)
    x["success_seen"] = d["success"][:, 1:].any(-1).astype(float)
    x["failed_final"] = d["failed"][:, -1].astype(float)
    return x


def alternatives(root, complete):
    audit = root/"cross-audit"
    protocol = generation(audit)
    paths = sorted((root/"cross").glob("*.npz"))
    if not paths:
        raise ValueError("Missing alternatives")
    if complete and len(paths) != len(split.task_order())*len(split.SEEDS)*len(split.CALLS):
        raise ValueError("Run the full analysis only on complete task groups")
    d = concatenate([branch(path, audit, protocol) for path in paths])
    for t in (ORIGINS+NEW_TASKS):
        if complete and (d["task"] == t).sum() != 30:
            raise ValueError("Incomplete test task")
    return d
