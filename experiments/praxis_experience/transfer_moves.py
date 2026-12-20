"""Generate continuous reach adjustments for objectives revealed after exploration.

Each history receives one target at the supplied endpoint and two opposing
position targets. The same bounded search uses the forward model available
to each controller. A new simulator rollout evaluates just the chosen action.
The score of the original seven alternatives is computed after planning.
The movement task measures horizontal targeting, independently of whether
the rest of the manipulation task would succeed.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import os
from pathlib import Path
import shutil
import time
import numpy as np

from challenge_model import design, factors, measure, update
from challenge_policy import KEEP, LABELS
from challenge_score import prior_data, protocol as verify
from challenge_worlds import FAMILIES, SEEDS, assignment, perturb
from grip_replay import initial_state
from loop_plan import SETTINGS_SHA, sha
from stream_policy import get_plan

RADIUS = 50.
TARGETS = ("center", "positive", "negative")
METHODS = ("nominal", "constant", "two_small", "two", "third_compact", "third_disagreement_small",
           "third_disagreement", "third_geometry", "three_pair", "three_spread")
BASES = np.array([(0., 0.), (1., 0.), (-1., 0.), (0., 1.), (0., -1.), (.5, .5)])
THRESHOLDS = (2., 5., 10.)


def objective(seed, u):
    rng = np.random.default_rng([425197, int(seed)])
    t = rng.uniform(-np.pi, np.pi)
    v = rng.uniform(12.5, 37.5)*np.array([np.cos(t), np.sin(t)])
    return u[-1, :2]*1000.+np.stack([np.zeros(2), v, -v])


def adjust(u, xy):
    """Vary only the two horizontal coordinates by a smooth ramp, measured in mm."""
    u = np.asarray(u, dtype=float)
    v = np.asarray(xy, dtype=float)
    if u.ndim != 2 or u.shape[1] != 13 or v.shape[-1] != 2 or not np.isfinite(v).all():
        raise ValueError("Invalid trajectory")
    if np.any(np.linalg.norm(v, axis=-1) > RADIUS+1.e-8):
        raise ValueError("Outside the action set")
    t = np.linspace(0., 1., len(u))
    ramp = t**3*(10.-15.*t+6.*t**2)
    z = np.broadcast_to(u, (*v.shape[:-1], *u.shape)).copy()
    z[..., :2] += v[..., None, :]*ramp[:, None]*.001
    return z


def terms(p):
    a, b = p[..., 0], p[..., 1]
    return np.stack([np.ones_like(a), a, b, a*a, a*b, b*b], axis=-1)


# At a fixed wrist orientation, all forward models are at most quadratic in
# this 2D adjustment. Six independent basis evaluations recover the function.
INVERT = np.linalg.inv(terms(BASES))


def coefficients(y):
    return np.einsum("ij,...jk->...ik", INVERT, y)


def evaluate(poly, points):
    return np.einsum("...pi,...ij->...pj", terms(points), poly)


@lru_cache(maxsize=8)
def grid(n):
    a = np.arange(-n, n+1)/n
    q = np.stack(np.meshgrid(a, a), axis=-1).reshape(-1, 2)
    # Prefer smaller adjustments for exact ties.
    return q[np.argsort(np.square(q).sum(1), kind="stable")]


def optimize(y, targets):
    """Use one deterministic coarse search and three refinements for every method."""
    poly = coefficients(y)
    best = np.zeros((*poly.shape[:-2], len(targets), 2))
    radius = 1.
    for n in (16, 5, 5, 5):
        points = best[..., None, :]+radius*grid(n)
        forecast = evaluate(poly[..., None, :, :], points)
        loss = np.square(forecast-targets[:, None, :]).sum(-1)
        loss[np.square(points).sum(-1) > 1.+1.e-12] = np.inf
        assert np.isfinite(loss.min(-1)).all()
        choice = loss.argmin(-1)
        best = np.take_along_axis(points, choice[..., None, None], axis=-2)[..., 0, :]
        radius /= n
    return RADIUS*best, evaluate(poly, best)


def fit_choices(support, paths, noises, ids, weights, params):
    fits, cache = {}, {}
    for i, label in enumerate(KEEP):
        choices = tuple(j for j in ids[LABELS.index(label)] if j >= 0)
        if choices not in cache:
            y = measure(support, choices, paths, noises)
            cache[choices] = update(factors(support, choices), y)
        fit = fits[label] = cache[choices]
        np.testing.assert_allclose(fit.weights(), weights[i], atol=1.e-7, rtol=1.e-7)
        np.testing.assert_allclose(np.concatenate(fit.mean), params[i], atol=1.e-7, rtol=1.e-7)
    return fits


def predict(query, fits, constant):
    values = dict(nominal=query.base, constant=query.base+constant)
    for k, fit in fits.items():
        values[k] = fit.predict(query)
        if k in ("two", "third_disagreement"):
            values[k+"_small"] = fit.predict(query, "small")
    return np.stack([values[label][:, -1] for label in METHODS])


def plan(root, mode, seed, history, coef, spec):
    start, moves, hand, noise, path, source = prior_data(root, mode, seed)
    with np.load(history/f"scored-{seed}.npz", allow_pickle=False) as f:
        assert str(f["protocol"]) == spec and str(f["source"]) == source and int(f["seed"]) == seed
        idx, w, params = f["probes"], f["probability"], f["parameters"]
    prior = design(coef, start, moves)
    fits = [fit_choices(prior, h, noise, ids, weights, b)
            for h, ids, weights, b in zip(hand, idx, w, params, strict=True)]
    offset = hand[:, 0, -1, :2].astype(float)*1000.-prior.base[0, -1]+noise[0, -1]
    # Reveal only the requested path and initial hand position at this stage.
    with np.load(path, allow_pickle=False) as f:
        u, now = f["query"][0], f["pose"]
    targets = objective(seed, u)
    query = design(coef, now, adjust(u, BASES*RADIUS))
    y = np.stack([predict(query, fit, a) for fit, a in zip(fits, offset, strict=True)])
    xy, forecast = optimize(y, targets)
    assert xy.shape == (len(FAMILIES), len(METHODS), len(TARGETS), 2)
    return path, source, u, targets, xy, forecast


def execute(env, scene, seed, u, targets, xy, path):
    start = env.reset(scene)
    state = initial_state(env)
    final = np.zeros_like(xy)
    counts = 0
    flags = np.zeros((*xy.shape[:-1], 3), dtype=int)
    for i, family in enumerate(FAMILIES):
        cache = {}
        for j in range(len(METHODS)):
            for k in range(len(TARGETS)):
                key = tuple(xy[i, j, k])
                if key not in cache:
                    adjusted = adjust(u, xy[i, j, k])
                    commands = perturb(seed, family, adjusted[:, :12])
                    env.reset(scene)
                    np.testing.assert_array_equal(initial_state(env), state)
                    for v, g in zip(commands, adjusted[:, -1], strict=True):
                        obs = env.step(v, float(g))
                    r = env.summary()
                    assert r["ticks"] == len(adjusted)
                    cache[key] = (1000.*obs.ee_pose[:2].astype(float),
                                  [r["bad_rows"], r["ik_misses"], int(r["object_off_table"])])
                final[i, j, k], flags[i, j, k] = cache[key]
        counts += len(cache)
    with np.load(path, allow_pickle=False) as f:
        np.testing.assert_array_equal(start.ee_pose, f["pose"])
        old = 1000.*f["measured"][:, :, -1, :2].astype(float)
        assert not np.any(f["query_flags"])
        np.testing.assert_array_equal(f["query"][0], u)
    # The best-of-seven score is retrospective and receives all outcomes.
    reference = np.linalg.norm(old[:, :, None]-targets[None, None], axis=-1)
    dist = np.linalg.norm(final-targets[None, None], axis=-1)
    return dist, reference, flags, counts, final


def freeze(root, history, out, mode):
    prev = verify(root, history)
    out.mkdir(parents=True, exist_ok=True)
    file = out/"protocol.json"
    info = dict(code=sha(__file__), settings=SETTINGS_SHA, parent=prev, mode=mode,
        seeds=SEEDS[mode], steps=24, families=FAMILIES, targets=TARGETS, thresholds=THRESHOLDS,
        labels=METHODS, radius=RADIUS, primary="Mean final XY distance across two opposing targets",
        primary_group="The four additional stresses, then each individual setting and the earlier stretch",
        success="Position within 5 mm. Sensitivities at 2 and 10 mm.",
        subset="Report all cases and the subset where every original movement misses the same target.",
        search="One output per method and objective. A shared radius and identical search grid.",
        evidence="Exploratory follow-up on the same settings. Evaluation targets are hidden until after calibration.")
    data = json.dumps(info, sort_keys=True, indent=1)+"\n"
    if file.exists():
        if file.read_text() != data:
            raise ValueError("Protocol changed")
    else:
        file.write_text(data)
    return prev, sha(file)


def trial(job):
    from praxis_sim.config import from_dict, SimConfig
    from praxis_sim.env import SimEnv
    root, history, out, mode, seed, coef, prev, spec = job
    t0 = time.monotonic()
    if shutil.disk_usage(root).free < 3*1024**3:
        raise OSError("Storage reserve")
    path, source, u, targets, xy, forecast = plan(root, mode, seed, history, coef, prev)
    _, _, task, scene = assignment(mode, seed)
    cfg = from_dict(SimConfig, json.loads((root/"settings.json").read_text())["config"])
    cfg.scene.assets_dir = os.environ["PRAXIS_SIM_CACHE"]
    cfg.task.name = task
    settings = cfg.env_config()
    settings.render = False
    with SimEnv(settings) as env:
        err, old, flags, unique, final = execute(env, scene, seed, u, targets, xy, path)
    dest = out/f"reach-{seed}.npz"
    if dest.exists():
        raise FileExistsError(dest)
    with dest.with_suffix(".partial").open("wb") as f:
        np.savez_compressed(f, source=source, protocol=spec, seed=seed, task=task, scene=scene,
                            targets=targets, xy=xy, predicted=forecast, achieved=final, distance=err,
                            candidates=old, flags=flags, executions=unique)
    dest.with_suffix(".partial").replace(dest)
    return seed, task, unique, int(flags.sum()), round(time.monotonic()-t0, 2)


def main(root, history, out, mode, workers, lock):
    assert sha(root/"settings.json") == SETTINGS_SHA
    prev, spec = freeze(root, history, out, mode)
    print("Protocol", spec, flush=True)
    if lock:
        return
    _, coef, _ = get_plan(root/"stream-plan")
    queue = [(root, history, out, mode, s, coef, prev, spec) for s in SEEDS[mode]
             if not (out/f"reach-{s}.npz").exists()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(trial, queue):
            print(*row, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("history", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--mode", choices=SEEDS, default="pilot")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--lock", action="store_true")
    a = p.parse_args()
    main(a.root, a.history, a.out, a.mode, a.workers, a.lock)
