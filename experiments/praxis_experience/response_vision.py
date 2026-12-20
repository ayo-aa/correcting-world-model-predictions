"""Test whether measured object motion in one camera supports active exploration.

Evaluate exactly the same prior histories and candidate commands as in the
full 3D sensor comparison. Only the feedback varies. The first measurement
and the outcome of a single selected action may enter the final forecast.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from response_data import Q, LABELS, archive_trials, new_trials, stack, subset, sha
from response_pixels import jacobian, load
from response_information import prior_policy
import response_memory as m
import response_score as sc

WIDTH = 2.5
MODES = ("screen", "camera", "opposite", "wide", "tight")
PRIMARY = "forecast-camera"


def camera_prior(source, pre, distance, sensor, width, visible, k=m.N_NEAR):
    # The nominal memory returns the predictions of earlier experiments
    # in the new coordinate frame. It uses no response from the new scene.
    reference = m.committee(source, pre, distance, "marker", k)
    projection = jacobian(pre)
    motion = reference.sensory[:, :, :, 2:]*m.WIDTH_MM
    px = np.einsum("bjd,bkpd->bkpj", projection, motion)/width
    if sensor != "screen":
        px *= visible[:, None, None, None]
    z = np.concatenate([reference.sensory[:, :, :, :2], px], axis=-1)
    return m.Memory(reference.weight, z, reference.forecast, reference.indices), projection


def response(p, frames, projection, which, width, sensor):
    if np.any((which < 0) | (which >= Q)):
        raise ValueError("Test responses cannot be observed")
    idx = np.arange(len(which)), which
    hand = m.reading(p, which, "grip")
    if sensor == "screen":
        delta = p["displacement"][idx][:, -1]
        return np.column_stack([hand, np.einsum("bij,bj->bi", projection, delta)/width]), np.ones(len(idx[0]), bool)
    visible = frames["seen"][idx][:, -1]
    move = frames["motion"][idx][:, -1]
    sign = -1 if sensor == "opposite" else 1
    return np.column_stack([hand, sign*move/width]), visible


def revise(bank, prior, which, measurement):
    values, visible = measurement
    z = bank.sensory[np.arange(len(which)), :, which]
    image = m.evidence(z, values[:, None])
    hand = m.evidence(z[:, :, :2], values[:, None, :2])
    return m.normalize(prior*np.where(visible[:, None], image, hand))


def estimate(source, query, frames, distance, mode, k=m.N_NEAR):
    if mode not in MODES:
        raise ValueError("Feedback mode")
    width = {"wide": WIDTH*2., "tight": WIDTH/2.}.get(mode, WIDTH)
    pre = m.inputs(query)
    mem, proj = camera_prior(source, pre, distance, mode, width, frames["initially"], k)
    see = lambda which: response(query, frames, proj, which, width, mode)
    zero = np.zeros(len(distance), int)
    one = revise(mem, mem.weight, zero, see(zero))
    policies = prior_policy(mem, pre)
    policies.update(m.select(mem, one, pre)[0])
    all_w = [one]
    for i in range(1, Q):
        j = np.full(len(zero), i)
        two = revise(mem, one, j, see(j))
        all_w.append(np.where(m.duplicate(pre, j)[:, None], one, two))
    return mem, np.stack(all_w, axis=1), policies


def readouts(source, test, inputs, fixed=None):
    dist = m.distances(m.inputs(test), m.inputs(source))
    weights = sc.stable_mix(test["task"], test["scene"], len(test["task"]))
    result, decisions, fixed_out = {}, {}, {}
    for key, d in dist.items():
        for mode in MODES:
            if key != "forecast" and mode not in ("screen", "camera"):
                continue
            name = key+"-"+mode
            mem, w, strategy = estimate(source, test, inputs, d, mode)
            r = sc.predicted(test, mem, w, strategy)
            if fixed is None:
                val = r["data"][:, 2:, sc.MEASURES.index("effect")]
                pick = int(sc.weighted(val, weights).argmin()+1)
            else:
                pick = fixed[name]
            fixed_out[name] = pick
            decisions[name] = strategy
            result.update(sc.label_results(test, r, pick, name))
    return result, decisions, fixed_out


def study(root, full, frames, phase):
    if phase == "pilot":
        test = subset(full, full["split"] == "pilot")
    elif phase == "source":
        test = subset(full, full["split"] == "eval")
    else:
        data = stack(new_trials(root, root/"response-locked"/"contacts"))
        test = subset(data, data["split"] == "held")
    n = len(test["task"])
    expected = dict(pilot=120, source=252, held=384)
    assert n == expected[phase]
    camera = load(frames, test)
    return test, camera


def compare(root, panel, frames, phase, scores, choices, fixed, out):
    src = root/"response-locked"/phase/"scores.npz"
    with np.load(src, allow_pickle=False) as f:
        base = dict(f)
    for k in ("scene", "task", "call", "cell"):
        np.testing.assert_array_equal(base[k], panel[k])
    sel = choices[PRIMARY]["active"]
    ind = (np.arange(len(sel)), sel)
    for k in ("forecast-grip", "forecast-marker", "images-grip", "proprio-marker"):
        for kind in ("one", "active", "fixed", "prior"):
            scores[k+"-"+kind] = base["score_"+k+"-"+kind]
    # Isolate the choice and the readout. Both receive exactly two measurements.
    def cost_on(name, picks):
        a = np.stack([scores[name+"-probe-"+a] for a in LABELS[1:]], axis=1)
        return a[np.arange(len(sel)), picks-1]
    for prior in ("forecast-grip", "forecast-marker"):
        scores[PRIMARY+"-chosen-by-"+prior] = cost_on(PRIMARY, base[prior+"-active-probe"])
    np.testing.assert_array_equal(scores[PRIMARY+"-active"], cost_on(PRIMARY, sel))
    np.testing.assert_allclose(scores["forecast-camera-prior"], scores["forecast-grip-prior"], atol=1.e-10)
    ids = sc.stable_mix(panel["task"], panel["scene"], len(sel))
    rows = {k: dict(zip(sc.MEASURES, sc.weighted(v, ids).tolist())) for k, v in scores.items()}
    contrasts = {}
    for alt in ("forecast-grip-active", "forecast-marker-active", "forecast-screen-active",
                "images-camera-active", "proprio-camera-active", PRIMARY+"-one", PRIMARY+"-fixed",
                PRIMARY+"-prior", PRIMARY+"-expected", PRIMARY+"-before", PRIMARY+"-uncertain",
                PRIMARY+"-random", "forecast-opposite-active",
                PRIMARY+"-chosen-by-forecast-grip", PRIMARY+"-chosen-by-forecast-marker"):
        for k in ("position", "effect", "decision"):
            index = sc.MEASURES.index(k)
            contrasts[k+"/"+alt] = scores[alt][:, index]-scores[PRIMARY+"-active"][:, index]
    for k in ("effect", "decision"):
        contrasts[k+"/expected-to-screen"] = (scores["forecast-screen-expected"]-scores["forecast-screen-active"])[:, sc.MEASURES.index(k)]
    colors = np.array([key.split("_")[0] if key != "button" else "red" for key in panel["body"]])
    visible = frames["seen"][:, 0, -1]
    if not visible.any():
        raise ValueError("The tracker could not measure any initial movement")
    displacement = frames["motion"][:, 0, -1]
    reference = np.einsum("bij,bj->bi", jacobian(panel), panel["displacement"][:, 0, -1])
    quality = np.linalg.norm(displacement-reference, axis=1)
    diag = dict(n=len(sel), initial=int(frames["initially"].sum()), original=int(visible.sum()),
                observed=int(frames["seen"][ind][:, -1].sum()), matches=int((colors == frames["color"]).sum()),
                median_deviation=float(np.median(quality[visible])), mean_deviation=float(np.mean(quality[visible])),
                same_as_expected=int((choices[PRIMARY]["expected"] == sel).sum()),
                changed_from_grip=int((base["forecast-grip-active-probe"] != sel).sum()),
                selected=np.bincount(sel, minlength=Q).tolist(), max_initial_rgb_mae=float(np.max(frames["mae"])))
    results = dict(phase=phase, source=sha(src), diagnostic=diag, fixed=fixed, means=rows,
                   intervals=sc.describe(panel, contrasts))
    dest = out/phase
    dest.mkdir(exist_ok=True, parents=True)
    (dest/"results.json").write_text(json.dumps(results, allow_nan=False, indent=1)+"\n")
    stored = {k: base[k] for k in ("task", "scene", "call", "cell")}
    stored.update({"metric_"+k: v for k, v in scores.items()})
    stored.update({k+"_"+name: values for k, item in choices.items() for name, values in item.items()})
    np.savez_compressed(dest/"decisions.npz", **stored)
    print(diag)
    print("camera", phase, "effects, decision error", [tuple(round(rows[k+"-active"][j], 3)
          for j in ("effect", "decision")) for k in ("forecast-grip", PRIMARY, "forecast-screen", "forecast-marker")])



def design(root, out, fixed):
    dependencies = ("response_pixels.py", "response_views.py", "image_tracks.py",
                    "response_vision.py", "response_information.py", "response_data.py",
                    "response_memory.py", "response_score.py")
    spec = dict(code={key: sha(Path(__file__).with_name(key)) for key in dependencies},
                base=sha(root/"response-locked"/"plan.json"), scale=WIDTH, fixed=fixed,
                hypotheses="Can camera feedback recover the gains obtained with a tracked object?",
                estimator="Select a color by proximity to the initial pinch path. Use terminal motion.",
                feedback="Update on grip and centroid change if the color is visible, otherwise use grip.",
                upper="Compare to ideal projection of the selected 3D displacement and exact 3D feedback.",
                sensitivity="Reverse the sign of the measurement and vary the width by a factor of two.",
                control="Choose as if the first outcome agreed with the predictive mean.",
                primary=PRIMARY, test=["effect", "decision"], modes=MODES,
                scheme="Keep the planned episodes, proposals, endpoints, weights and intervals unchanged.")
    contents = json.dumps(spec, sort_keys=True, indent=2)+"\n"
    out.mkdir(exist_ok=True, parents=True)
    path = out/"plan.json"
    if not path.exists():
        path.write_text(contents)
    if path.read_text() != contents:
        raise ValueError("The archived protocol or pilot choices changed")
    return sha(path)


def run(root, frames, phase, out):
    full = stack(archive_trials(root))
    source = subset(full, full["split"] == "train")
    assert len(source["task"]) == 1021
    pilot, obs = study(root, full, frames, "pilot")
    results, choices, fixed = readouts(source, pilot, obs)
    print("Protocol", design(root, out, fixed), "fixed", fixed, flush=True)
    if phase == "pilot":
        return compare(root, pilot, obs, phase, results, choices, fixed, out)
    test, obs = study(root, full, frames, phase)
    values, select, fixed_out = readouts(source, test, obs, fixed)
    assert fixed_out == fixed
    return compare(root, test, obs, phase, values, select, fixed, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("frames", type=Path)
    parser.add_argument("phase", choices=("pilot", "source", "held"))
    parser.add_argument("output", type=Path)
    opts = parser.parse_args()
    run(opts.root, opts.frames, opts.phase, opts.output)
