"""At what point does a discrepancy between forecast and observation matter?

Plan both movements before reading any outcomes, assuming the first observation
will equal its predicted mean. Hold both actions fixed. Open neither, just the
first, just the second, or both readings. In a separate control, replace a
reading with the current forecast of that reading. For camera feedback the
replacement only knows whether a color was initially available.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from response_data import Q, subset, stack, archive_trials, new_trials, sha
import response_memory as model
import response_score as metrics
from response_information import prior_policy

PAIRS = dict(neither=("skip", "skip"), first=("actual", "skip"), second=("skip", "actual"),
             both=("actual", "actual"), assumed=("expected", "expected"),
             assume_second=("actual", "expected"), assume_first=("expected", "actual"),
             invert_second=("actual", "reverse"))
MEASURES = ("position", "effect", "decision")
COMPARE = (("neither", "first"), ("neither", "second"), ("neither", "both"),
           ("first", "both"), ("second", "both"), ("assumed", "both"),
           ("assume_first", "both"), ("assume_second", "both"), ("invert_second", "both"))


def controls(mem, p, sense, initial_visible, update):
    """The policy cannot ask about a future objective or a test outcome."""
    first = np.zeros(len(mem.weight), int)
    next_action = prior_policy(mem, p)["expected"]
    if not np.all((next_action > 0) & (next_action < Q)):
        raise ValueError("Invalid probe")
    if model.duplicate(p, next_action).any():
        raise ValueError("Redundant experiment")

    def revise(w, idx, mode):
        if mode == "skip":
            return w
        means = np.einsum("bk,bks->bs", w, mem.sensory[np.arange(len(w)), :, idx])
        if mode == "expected":
            y, visible = means, initial_visible
        else:
            y, visible = sense(idx)
            if mode == "reverse":
                y = 2.*means-y
        return update(mem, w, idx, (y, visible))

    w = {}
    for name, (a, b) in PAIRS.items():
        w[name] = revise(revise(mem.weight, first, a), next_action, b)
    return next_action, w


def predictions(train, test, dist, kind, cam=None):
    pre = model.inputs(test)
    if kind == "camera":
        from response_vision import WIDTH, camera_prior, response, revise
        initial = cam["initially"]
        mem, proj = camera_prior(train, pre, dist, kind, WIDTH, initial)
        def sense(j):
            return response(test, cam, proj, j, WIDTH, kind)
    else:
        mem = model.committee(train, pre, dist, kind)
        initial = np.ones(len(dist), bool)
        def sense(j):
            return model.reading(test, j, kind), initial
        def revise(x, prior, idx, z):
            return model.update(x, prior, idx, z[0])
    actions, weights = controls(mem, pre, sense, initial, revise)
    return mem, actions, weights


def score(p, bank, actions, weights, expected):
    g = model.objectives(p)
    truth = p["displacement"][:, Q:, -1]
    loss = model.distances_to_goal(truth[:, None], g)[:, 0]
    w = np.stack(list(weights.values()), axis=1)
    y = model.means(bank, w)
    values = model.expected_errors(bank, w, g)
    scored, prefs = metrics.assess(truth, loss, y, values)
    names = list(weights)
    scores = dict(zip(names, np.moveaxis(scored, 1, 0), strict=True))
    np.testing.assert_array_equal(actions, expected["probe"])
    np.testing.assert_allclose(scores["both"], expected["both"], rtol=0., atol=1.e-8)
    mix = metrics.stable_mix(p["task"], p["scene"], len(actions))
    means = {k: dict(zip(metrics.MEASURES, metrics.weighted(v, mix).tolist()))
             for k, v in scores.items()}
    diff = {}
    aggregate = {}
    goal_w = np.array([.5]+[1/12.]*6)
    for a, b in COMPARE:
        label = a+"-to-"+b
        for k in MEASURES:
            j = metrics.MEASURES.index(k)
            diff[label+"/"+k] = scores[a][:, j]-scores[b][:, j]
        changed = prefs[:, names.index(a)] != prefs[:, names.index(b)]
        aggregate[label] = dict(changes=int(changed.sum()), rate=float(mix@changed@goal_w))
    return (dict(n=len(actions), effects=means, paired=metrics.describe(p, diff), choices=aggregate),
            dict(probe=actions, scores=scored, selected=prefs, names=np.array(names)))


def reference(src, group, view, kind):
    if kind == "camera":
        with np.load(src/"vision-analysis"/group/"decisions.npz") as a:
            key = view+"-camera"
            return dict(probe=a[key+"_expected"], both=a["metric_"+key+"-expected"])
    folder = "response-information" if group == "source" else "held-information"
    with np.load(src/folder/(view+".npz")) as a:
        return dict(probe=a[kind+"-expected"], both=a["score_"+kind+"-expected"])


def plan(root, out):
    codes = ("response_value.py", "response_information.py", "response_vision.py",
             "response_memory.py", "response_score.py", "response_pixels.py", "response_data.py")
    spec = dict(code={key: sha(Path(__file__).with_name(key)) for key in codes},
                base=sha(root/"response-locked"/"plan.json"), pairs=PAIRS, contrasts=COMPARE,
                question="Does observing a discrepancy matter when both probes are chosen in advance?",
                mask="Hide the outcome, then replace it with its conditional mean or reflect it about the mean.",
                values=MEASURES, feedback=["grip", "marker", "camera"],
                design="Use the expected first outcome to select one movement. Keep both movements fixed.",
                inference="Average the effects of the 24 movements within each decision. Preserve the original sampling units.")
    out.mkdir(exist_ok=True, parents=True)
    content = json.dumps(spec, sort_keys=True, indent=2)+"\n"
    path = out/"plan.json"
    if not path.exists():
        path.write_text(content)
    if path.read_text() != content:
        raise ValueError("Changed protocol")
    return sha(path)


def run(root, group, out, camera):
    protocol = plan(root, out)
    pool = stack(archive_trials(root))
    source = subset(pool, pool["split"] == "train")
    if group == "source":
        panel = subset(pool, pool["split"] == "eval")
    else:
        other = stack(new_trials(root, root/"response-locked"/"contacts"))
        panel = subset(other, other["split"] == "held")
    assert len(panel["scene"]) == (252 if group == "source" else 384)
    with np.load(root/"response-locked"/group/"scores.npz", allow_pickle=False) as f:
        for k in ("scene", "cell", "task", "call"):
            np.testing.assert_array_equal(panel[k], f[k])
    if camera:
        from response_pixels import load
        frames, sensors = load(root/"rgb-measure", panel), ("camera",)
    else:
        frames, sensors = None, model.SENSE
    dist = model.distances(model.inputs(panel), model.inputs(source))
    dest = out/group
    dest.mkdir(exist_ok=True, parents=True)
    for kind in sensors:
        info = dict(protocol=protocol, feedback=kind, phase=group)
        for key, d in dist.items():
            pred = predictions(source, panel, d, kind, frames)
            result, detail = score(panel, *pred, reference(root, group, key, kind))
            info[key] = result
            print(key, kind, [(k, round(v["effect"], 4)) for k, v in result["effects"].items()], flush=True)
            np.savez_compressed(dest/(kind+"-"+key+".npz"), **detail)
        (dest/(kind+".json")).write_text(json.dumps(info, allow_nan=False, indent=1)+"\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("phase", choices=("source", "held"))
    ap.add_argument("output", type=Path)
    ap.add_argument("--camera", action="store_true")
    options = ap.parse_args()
    run(options.root, options.phase, options.output, options.camera)
