"""Compare a common correction to a change in object response during a movement.

The first rule adapts the accumulated observation error in section 4.2 of
https://arxiv.org/html/2605.15705v2 to a tracked two-dimensional position.
This implementation has a different representation and controller from the
paper. A common offset cancels in every difference of two predictions. The
second rule uses the part of the discrepancy aligned with past gripper motion
to adjust how much of each new gripper movement the object will follow.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from continuation_data import project, visible, sha, check
from continuation_learning import rules
from continuation_score import METRICS, measure, protocol
from response_memory import objectives, distances_to_goal
from response_data import subset
from response_score import stable_mix, describe

GAINS = (0., .125, .25, .5, .75, 1.)
SOURCES = ("kinematic", "praxis")
ACTIONS = ("offset", "slope")
STEPS = (3, 9)
NAMES = tuple(f"{a}-{b}" for a in SOURCES for b in ACTIONS)


def inverse_projection(tip):
    """Recover only the component visible from the exterior camera, in mm."""
    u = tip[:, None]
    h = np.eye(3)[None]*.0005
    jacobian = (project(u+h)-project(u-h)).transpose(0, 2, 1)
    return np.linalg.pinv(jacobian)


def observation(p):
    """Provide equal time windows to each rule and ignore invisible pairs."""
    observed = np.concatenate([p["past"], p["now"][:, None]], axis=1)[:, :, 0]
    dream = p["dream"][:, :2, 0]
    seen = observed[:, :, 0].astype(bool)
    real = np.diff(observed[:, :, 1:3], axis=1)
    # The first imagined movement starts at the measured initial position.
    predicted = np.diff(np.concatenate([observed[:, :1, 1:3], dream[:, :, 1:3]], axis=1), axis=1)
    tip = p["pinch"]
    grip = p["cmd"][:, :9, 12]
    step = np.diff(tip, axis=1)
    movement = np.cumsum(step*(grip[..., None] >= .5), axis=1)
    frame = project(tip[:, :1]+movement[:, [2, 8]])
    expected = np.diff(np.concatenate([project(tip[:, :1]), frame], axis=1), axis=1)
    valid = seen[:, :-1] & seen[:, 1:]
    visible_dream = dream[:, :, 0].astype(bool)
    ok = valid & visible_dream & np.column_stack((np.ones(len(real), bool), visible_dream[:, 0]))
    error = dict(kinematic=(real-expected)*valid[..., None], praxis=(real-predicted)*ok[..., None])
    return dict(error=error, expected=expected, projection=inverse_projection(tip[:, -1]),
                visible=dict(kinematic=valid, praxis=ok))


def forecast(prior, z, source, action, gain):
    if not (source in SOURCES and action in ACTIONS and gain in GAINS):
        raise ValueError("Unknown update")
    e = z["error"][source]
    # At tick 9 the error from the first interval has passed one feedback
    # update. A missing measurement contributes zero innovation.
    err = e[:, 1]+(1.-gain)*e[:, 0]
    if action == "offset":
        delta = np.einsum("bij,bj->bi", z["projection"], err)
        return prior+gain*delta[:, None]
    delta = z["expected"]*z["visible"][source][..., None]
    direction = delta[:, 1]+(1.-gain)*delta[:, 0]
    # Four squared pixels of regularization damp updates during tiny movements.
    slope = np.sum(err*direction, axis=-1)/(np.square(direction).sum(-1)+4.)
    return prior*(1.+gain*slope.clip(-1., 1.))[:, None, None]


def setup(p):
    q = visible(p)
    return rules(q)["gated"], observation(q)


def select(p):
    if set(p["split"]) != {"pilot"}:
        raise ValueError("Tune gains only on separate pilot data")
    base, z = setup(p)
    w = stable_mix(p["task"], p["scene"], len(base))
    grid = {}
    for name in NAMES:
        quality = []
        for gain in GAINS:
            y = forecast(base, z, *name.split("-"), gain)
            error = y[:, 0]-p["nominal"]
            quality.append(float(w@np.square(error).sum(1)))
        grid[name] = dict(gain=GAINS[int(np.argmin(quality))], mse=quality)
    return grid


def plan(root, gains):
    design = dict(primary=protocol(root), code=sha(__file__), source="https://arxiv.org/html/2605.15705v2#S4.SS2",
                  interpretation="Observer-inspired camera control for the gripper model. No latent guidance.",
                  gains=GAINS, target="Minimum squared error on the original continuation in the pilot only.",
                  study="Apply the same tuned rule to every candidate. Score errors, differences and decisions.",
                  sensitivity="Also test gain 0.5 regardless of the pilot result.",
                  projection="First-order minimum-norm 3D motion in the exterior camera plane at the pinch.",
                  windows="Use relative displacements during ticks 0-3 and 3-9, with one feedback update.",
                  secondary="The simple gate did well on the pilot. Compare two ways to update this prior.",
                  tuning=gains)
    path = root/"observer.json"
    text = json.dumps(design, sort_keys=True, indent=2)+"\n"
    if not path.exists():
        path.write_text(text)
    if path.read_text() != text:
        raise ValueError("Observer plan changed")
    return sha(path)


def run(root, phase):
    with np.load(root/"native.npz", allow_pickle=False) as f:
        original = dict(f)
    check(original, True)
    gains = select(subset(original, original["split"] == "pilot"))
    print("Plan", plan(root, gains), {k: v["gain"] for k, v in gains.items()})
    if phase == "plan":
        return
    native = phase == "native"
    if native:
        trials = original
    else:
        with np.load(root/("cross.npz" if phase == "held" else "archive.npz"), allow_pickle=False) as f:
            trials = dict(f)
        check(trials, phase != "held")
    p = subset(trials, trials["split"] == ("held" if phase == "held" else "eval"))
    base, z = setup(p)
    predictions = {"base": base}
    for name, info in gains.items():
        for setting, gain in (("", info["gain"]), ("-half", .5)):
            predictions[name+setting] = forecast(base, z, *name.split("-"), gain)
    goal = objectives(visible(p))
    scores = {}
    for k, v in predictions.items():
        if native:
            scores[k] = np.linalg.norm(v[:, 0]-p["nominal"], axis=1, keepdims=True)
        else:
            pref = distances_to_goal(v[:, None], goal)[:, 0]
            s, _ = measure(p["displacement"], v, pref, goal, p["flags"][:, :, 0])
            if "-offset" in k:
                np.testing.assert_allclose(s[:, 1:4], scores["base"][:, 1:4], atol=1.e-8, rtol=0.)
            scores[k] = s
    result = {}
    for j, metric in enumerate(("original",) if native else METRICS):
        values = {k: v[:, j] for k, v in scores.items()}
        values.update({"gain_"+k: scores["base"][:, j]-v[:, j] for k, v in scores.items() if k != "base"})
        result[metric] = describe(p, values)
        if metric in ("original", "effect", "improvement"):
            print(metric, {k: round(v["mean"], 4) for k, v in result[metric].items() if k in scores})
    dest = root/("observer-"+phase)
    dest.mkdir(exist_ok=True)
    np.savez_compressed(dest/"observer.npz", **predictions, **{"score_"+k: v for k, v in scores.items()})
    (dest/"statistics.json").write_text(json.dumps(result, sort_keys=True, indent=1, allow_nan=False)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("phase", choices=("plan", "native", "source", "held"))
    args = p.parse_args()
    run(args.root, args.phase)
