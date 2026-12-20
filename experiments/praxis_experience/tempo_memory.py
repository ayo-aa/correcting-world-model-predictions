"""Infer a controller delay from an earlier movement on a different task.

Fit the nominal hand response only on the first 21 ticks of 32 H100 training
episodes. Estimate a discrete delay from four noisy arm observations on the
other task. Evaluate whether timing changes to an internally imagined video
restore the movement the same CPU model would execute under normal physics.
The controller never sees the reference trajectory or the test outcomes.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np

from native_tempo import CELLS, TASKS, HELD, PILOTS, STEPS
from timing_probe import phases

DELAYS = (0, 2)
TICKS = (3, 6, 12, 18)
SENSOR_MM = .7
LAGS = 6
METHODS = ("raw", "first", "sham", "reverse", "final", "final_sham", "half",
           "double", "direct", "inverse", "always_first", "always_direct")
CONTRASTS = (("first_plus", "first_minus"), ("sham_plus", "sham_minus"),
             ("final_plus", "final_minus"), ("advance", "delay"))
SUPPORT = {task+"-"+str(s): TASKS[1-j]+"-"+str(2124+s-2000 if s < 2100 else 2116+s-2200)
           for j, task in enumerate(TASKS) for s in (*range(2000, 2004), *range(2200, 2208))}
TRAIN = tuple(task+"-"+str(s) for task in TASKS for s in range(2100, 2116))
assert not set(TRAIN).intersection(SUPPORT.values())
assert set(SUPPORT) == set(HELD+PILOTS)


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def delay(u, n):
    """Match the queue used for the earlier physical arm trials."""
    if n not in DELAYS or u.shape != (STEPS, 13):
        raise ValueError("Expected one 21-step command sequence and a supported delay")
    v = u.copy()
    v[:, :12] = u[np.maximum(0, np.arange(len(u))-n), :12]
    return v


def regressors(start, poses):
    """Predict next measured position from the last six requested positions."""
    x = np.asarray(poses, float)[:, :3]
    initial = np.asarray(start, float)[:3]
    ids = np.arange(len(x))[:, None]-np.arange(LAGS)[None]
    rows = np.where((ids >= 0)[:, :, None], x[ids.clip(0)], initial)
    # Learn a residual in mm. Features are translation-invariant increments.
    extended = np.concatenate([rows, np.broadcast_to(initial, (len(x), 1, 3))], axis=1)
    velocity = 1000.*(extended[:, :-1]-extended[:, 1:])
    return np.column_stack([np.ones(len(x)), velocity.reshape(len(x), -1)])


def forecast(coef, start, u, lag):
    v = delay(u, lag)
    change = np.einsum("ij,jk->ik", regressors(start, v), coef)
    return v[:, :3].astype(float) + change/1000.


def load_command(root, name):
    with np.load(root/"tapes"/(name+".npz"), allow_pickle=False) as f:
        meta = json.loads(str(f["info"]))
        assert meta["passed"] and meta["name"] == name and meta["split"] == "train"
        assert f["length"][0] == STEPS and f["start"][0] == 0
        u = np.column_stack([f["pose"][:STEPS], f["grip"][:STEPS]])
        hand = f["hand"][:STEPS+1].astype(float)
        return u.astype(float), hand, str(f["original_sha"])


def fit(root):
    x, y = [], []
    for name in TRAIN:
        u, hand, _ = load_command(root, name)
        x.append(regressors(hand[0], u))
        y.append(1000.*(hand[1:, :3]-u[:, :3]))
    X, Y = np.vstack(x), np.vstack(y)
    reg = 10.*np.eye(X.shape[1])
    reg[0, 0] = 0.
    gram = np.einsum("ki,kj->ij", X, X)+reg
    target = np.einsum("ki,kj->ij", X, Y)
    coefficients = np.linalg.solve(gram, target)
    assert np.isfinite(coefficients).all()
    np.testing.assert_allclose(np.einsum("ij,jk->ik", gram, coefficients), target, rtol=1.e-9, atol=1.e-9)
    return coefficients


def estimate(coef, start, u, observed):
    if observed.shape != (len(TICKS), 3) or not np.isfinite(observed).all():
        raise ValueError("Invalid hand readings")
    predicted = np.stack([forecast(coef, start, u, lag)[np.array(TICKS)-1] for lag in DELAYS])
    error = np.linalg.norm(predicted-observed, axis=-1).mean(1)*1000.
    return DELAYS[int(np.argmin(error))], error


def infer(root, coef, key):
    origin = SUPPORT[key]
    if origin.rsplit("-", 1)[0] == key.rsplit("-", 1)[0]:
        raise ValueError("Experience must come from the opposite task")
    u, hand, check = load_command(root, origin)
    path = root/"arm"/(origin+".npz")
    seed = int(origin.rsplit("-", 1)[1])
    err = np.random.default_rng([330715, seed, TASKS.index(origin.rsplit("-", 1)[0])])
    sensor_noise = err.normal(0., SENSOR_MM/1000., (len(TICKS), 3))
    with np.load(path, allow_pickle=False) as a:
        assert bool(a["nominal_bitwise"]) and str(a["original_sha"]) == check
        assert int(a["tick"][0]) == 0 and str(a["moves"][0]) == "original"
        np.testing.assert_array_equal(a["horizons"], TICKS)
        labels = [tuple(x) for x in a["worlds"]]
        source = [labels.index((1., d)) for d in DELAYS]
        obs = a["sensor"][0, source, 0, :, :3].astype(float)
        np.testing.assert_array_equal(obs[0], hand[list(TICKS), :3])
        if a["flags"][0, source, 0].any():
            raise ValueError(f"Infeasible previous motion {origin}")
    rows = [estimate(coef, hand[0], u, y+sensor_noise) for y in obs]
    return dict(source=origin, archive=digest(path), estimated=[r[0] for r in rows],
                error_mm=[r[1].tolist() for r in rows])


def alternatives(cells):
    if cells.shape != (len(CELLS), STEPS, 13):
        raise ValueError("Incomplete native timing comparison")
    data = dict(zip(CELLS, cells, strict=True))
    raw = data["reference"]
    k, l = phases()
    for key, idx in (("advance", k), ("delay", l), ("full", np.minimum(np.arange(STEPS)+2, STEPS-1))):
        p = raw.copy()
        p[:, :12] = raw[idx, :12]
        data[key] = p
    return data


def decide(method, estimated):
    """Read only the scalar delay learned during the support movement."""
    if method not in METHODS or estimated not in DELAYS:
        raise ValueError("Unrecognized method or controller delay")
    if method == "always_first":
        return "first_plus"
    if method == "always_direct":
        return "advance"
    if estimated == 0:
        return "reference"
    known = {"raw": "reference", "reverse": "first_minus", "direct": "advance", "inverse": "full"}
    return known.get(method, method+"_plus")
