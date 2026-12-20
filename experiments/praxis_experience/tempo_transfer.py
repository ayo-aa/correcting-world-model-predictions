"""Evaluate arm tracking after transferring a previous delay measurement.

The unmodified CPU policy under ordinary physics defines the desired motion.
A past trial on another task supplies a delay estimate. We compare executing
the native video interventions, a direct retiming with the same endpoints,
and an explicit inverse schedule. The physical score uses measured positions,
including motion perpendicular to the intended timing change. Predicted
motion and achieved movement are distinct endpoints.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import numpy as np

from tempo_memory import (TRAIN, SUPPORT, DELAYS, HELD, PILOTS, STEPS, TICKS, SENSOR_MM,
                          METHODS, CONTRASTS, decide, fit, infer, alternatives, delay, forecast, digest)
from native_tempo_score import process
from native_readout import uncertainty
from grip_replay import initial_state

ACTIONS = ("reference", "first_plus", "first_minus", "sham_plus", "sham_minus",
           "final_plus", "final_minus", "final_sham_plus", "final_sham_minus",
           "half_plus", "double_plus", "advance", "delay", "full")
OUTCOMES = ("path_mm", "middle_mm", "end_mm", "max_mm", "orientation_deg", "grip",
            "ik_misses", "bad_rows", "off_table", "success")
PAIRS = (("raw", "first"), ("sham", "first"), ("reverse", "first"),
         ("first", "direct"), ("first", "inverse"), ("raw", "direct"),
         ("raw", "inverse"), ("first", "final"), ("final_sham", "final"),
         ("first", "half"), ("first", "double"), ("always_first", "first"),
         ("always_direct", "direct"))
MODELS = ("frozen", "estimated", "wrong")


def freeze(root, folder):
    folder.mkdir(exist_ok=True, parents=True)
    program = Path(__file__)
    desc = dict(study="Delay correction using a prior movement on another task",
        code={k: digest(program.with_name(k)) for k in ("tempo_memory.py", "tempo_transfer.py",
              "native_tempo.py", "native_tempo_score.py", "timing_probe.py", "grip_replay.py")},
        settings=digest(root/"settings.json"), pilot=PILOTS, holdout=HELD, experiences=SUPPORT,
        fit=TRAIN, delays=DELAYS, sensor=TICKS, std_mm=SENSOR_MM,
        measurements="One previous 18-tick movement with four noisy readings. Identical noise for both delays.",
        target="The hand trajectory under the original CPU proposal in the nominal simulator.",
        primary="Mean 3D distance in mm at steps 1 to 21 under a two-step delay. Compare first with raw, sham and direct.",
        retention="Track any harm from compensation when the actuator is unchanged.",
        predictive="Contrast in the measured hand trajectories across unexecuted pairs starting from the same state.",
        uncertainty="Resample scene IDs with both tasks together. The eight pairs form an exploratory sample.",
        actions=ACTIONS, methods=METHODS, comparisons=PAIRS, contrasts=CONTRASTS, outcomes=OUTCOMES,
        units="CPU simulation of the first reach, independent of later execution. Avoid interpreting a reach as task success.")
    path = folder/"protocol.json"
    data = json.dumps(desc, indent=2, sort_keys=True, allow_nan=False)+"\n"
    if path.exists():
        if path.read_text() != data:
            raise ValueError("Intervention specification changed")
    else:
        path.write_text(data)
    return digest(path)


def rms_parts(poses, reference):
    # The robot reports rotations in unit quaternions, with scalar first.
    d = np.linalg.norm(poses[:, :3]-reference[:, :3], axis=1)*1000.
    p, q = poses[:, 3:7], reference[:, 3:7]
    sim = np.sum(p*q, axis=1) / (np.linalg.norm(p, axis=1)*np.linalg.norm(q, axis=1))
    angle = np.degrees(2.*np.arccos(np.abs(sim).clip(0., 1.)))
    return [d.mean(), d[5:15].mean(), d[-1], d.max(), angle.mean(), np.abs(poses[:, 7]-reference[:, 7]).mean()]


def simulate(env, scene, initial, u):
    env.reset(scene)
    np.testing.assert_array_equal(initial_state(env), initial)
    samples = []
    for row in u:
        obs = env.step(row[:12], float(row[-1]))
        samples.append(np.r_[obs.ee_pose, obs.grip])
    record = env.summary()
    assert record["ticks"] == STEPS
    return np.asarray(samples, dtype=float), np.array([record["ik_misses"], record["bad_rows"],
                                                       record["object_off_table"], record["success"]], dtype=int)


def performance(proposals, observed, flags, coef, pose, guesses):
    """Compare achieved positions with the unchanged physical trajectory."""
    truth = observed[0, 0]
    scores, predictions, selected = [], [], []
    for i, lag in enumerate(DELAYS):
        guess = guesses[i]
        ids = np.array([ACTIONS.index(decide(key, guess)) for key in METHODS])
        score = np.array([rms_parts(observed[i, k], truth) + flags[i, k].tolist() for k in ids])
        scores.append(score)
        selected.append(ids)
        forecasts = []
        for proposed_lag in (0, guess, 2-guess):
            x = np.stack([forecast(coef, pose, proposals[n], proposed_lag) for n in ACTIONS])
            residual = 1000.*(x-observed[i, :, :, :3])
            absolute = np.linalg.norm(residual, axis=-1).mean()
            diff = [np.linalg.norm(residual[ACTIONS.index(a)]-residual[ACTIONS.index(b)], axis=-1).mean()
                    for a, b in CONTRASTS]
            forecasts.append([absolute, np.mean(diff), *diff])
        predictions.append(forecasts)
    value = np.stack(scores)
    assert value.shape == (len(DELAYS), len(METHODS), len(OUTCOMES))
    assert np.isfinite(value).all() and np.isfinite(predictions).all()
    assert np.isclose(value[0, 0, 0], 0.)
    return value, np.stack(predictions), np.stack(selected)


def one(root, cfg, spec, folder, key, coef):
    from praxis_sim.config import SimConfig, from_dict
    from praxis_sim.env import SimEnv
    src = root/"native-tempo"/(key+".npz")
    path = folder/(key+".npz")
    if not src.exists():
        return
    if path.exists():
        with np.load(path, allow_pickle=False) as f:
            assert str(f["spec"]) == spec and str(f["source_sha"]) == digest(src)
        return
    report = process(src)
    if not report["complete"]:
        return
    memory = infer(root, coef, key)
    with np.load(src, allow_pickle=False) as f:
        proposals = alternatives(f["commands"])
        prompt = str(f["prompt"])
    config = from_dict(SimConfig, cfg)
    config.task.name = report["task"]
    config.scene.assets_dir = os.environ["PRAXIS_SIM_CACHE"]
    options = config.env_config()
    options.render = False
    scene = report["scene"]
    with SimEnv(options) as env:
        reset = env.reset(scene)
        assert prompt == env.prompt
        initial = initial_state(env)
        pose = reset.ee_pose.copy()
        with np.load(root/"tapes"/(key+".npz"), allow_pickle=False) as tape:
            np.testing.assert_allclose(tape["hand"][0], pose, atol=1.e-6, rtol=0.)
        rows = [simulate(env, scene, initial, delay(proposals[a], lag)) for lag in DELAYS for a in ACTIONS]
        repeated = simulate(env, scene, initial, delay(proposals["reference"], 0))
        for a, b in zip(rows[0], repeated, strict=True):
            np.testing.assert_array_equal(a, b)
    motion, flags = [np.stack(k).reshape(len(DELAYS), len(ACTIONS), -1) for k in zip(*rows, strict=True)]
    motion = motion.reshape(len(DELAYS), len(ACTIONS), STEPS, 8)
    scores, errors, select = performance(proposals, motion, flags, coef, pose, memory["estimated"])
    with path.with_suffix(".partial").open("wb") as f:
        np.savez_compressed(f, motion=motion, scores=scores, predictions=errors, memory=json.dumps(memory),
              actions=ACTIONS, labels=METHODS, outcomes=OUTCOMES, models=MODELS, selected=select, flags=flags,
              coefficients=coef, hand_start=pose, scene=scene, key=key, spec=spec, source_sha=digest(src))
    path.with_suffix(".partial").replace(path)
    print(key, memory["estimated"], np.round(scores[1, :, 0], 3), flush=True)


def analyze(folder, group, spec):
    records = []
    for key in group:
        path = folder/(key+".npz")
        if not path.is_file():
            continue
        with np.load(path, allow_pickle=False) as f:
            assert str(f["key"]) == key and str(f["spec"]) == spec
            row = (key, int(f["scene"]), f["scores"], f["predictions"],
                   np.asarray(json.loads(str(f["memory"]))["estimated"]))
            records.append(row)
    counts = {}
    for row in records:
        counts[row[1]] = counts.get(row[1], 0)+1
    pairs = [r for r in records if counts[r[1]] == 2]
    r = dict(observed=len(records), paired=len(pairs)//2, expected=len(group), complete=len(pairs) == len(group))
    if not pairs:
        return r
    _, ids, scores, pred, estimated = map(np.stack, zip(*pairs, strict=True))
    for i, lag in enumerate(DELAYS):
        out = dict(identified=int(np.sum(estimated[:, i] == lag)), cases=len(pairs))
        out["controls"] = {k: dict(zip(OUTCOMES, vals.tolist(), strict=True))
                           for k, vals in zip(METHODS, scores[:, i].mean(0), strict=True)}
        out["prediction"] = {k: dict(zip(("absolute_mm", "difference_mm", "first", "sham", "final", "direct"),
                              vals.tolist(), strict=True)) for k, vals in zip(MODELS, pred[:, i].mean(0), strict=True)}
        out["prediction_gain"] = {k: uncertainty(ids, pred[:, i, 0, j]-pred[:, i, 1, j])
                                  for j, k in enumerate(("absolute", "difference"))}
        r[str(lag)] = out
    for label, v in (("normal", scores[:, 0]), ("shift", scores[:, 1]), ("equal", scores.mean(1))):
        contrasts = {}
        for a, b in PAIRS:
            delta = v[:, METHODS.index(a), 0]-v[:, METHODS.index(b), 0]
            contrasts[a+"-to-"+b] = dict(interval=uncertainty(ids, delta),
                  better=int(np.sum(delta>1.e-7)), worse=int(np.sum(delta< -1.e-7)))
        r[label] = contrasts
    return r


def main(root, out, plan):
    spec = freeze(root, out)
    print("Delay transfer protocol", spec, flush=True)
    if plan:
        return
    cfg = json.loads((root/"settings.json").read_text())["config"]
    coef = fit(root)
    for key in PILOTS + HELD:
        one(root, cfg, spec, out, key, coef)
    record = {k: analyze(out, cases, spec) for k, cases in (("pilot", PILOTS), ("held", HELD))}
    (out/"summary.json").write_text(json.dumps(record, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--plan", action="store_true")
    a = p.parse_args()
    main(a.root, a.out, a.plan)
