"""Post hoc comparison of finite command histories with recurrent sensor models.

December 20, 2026. The original development results motivated this control.
The grid below reproduces the exploratory search. Selection uses tray layouts
only. The 54 development layouts remain exploratory for this analysis.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from collect_response import sha
import drive_evidence as evidence
import drive_outcomes as outcomes
import drive_sensor as sensor
from drive_control import HYPOTHESES
from drive_sensor import LABELS, check
from lock_drive import PROGRAMS, proposals
from paired_layouts import stratified
from score_drive import distributions, measured

DATE = "2026-12-20"
LOCK = "5030673f1b4cab1450bbd7f73682d0b3aed5c36450b9197f8f045a3eccb3849d"
LAGS = (3, 5, 7, 12)
FAMILIES = ("linear", "directional", "quadratic")
RIDGE = .001
GRID = tuple((family, k) for family in FAMILIES for k in LAGS)
DRAW_COUNT, SEED = 20000, 622765
GROUPS = {**{name: [i] for i, name in enumerate(LABELS)}, "new_waveforms": [2, 3],
          "all": list(range(5))}
PROBES = {"original": "routine", "close_open": "combined", "fixed_pair": "fixed_pair"}


def design(u, initial, family, lag):
    """Read the latest command and earlier values, oldest first, at each tick."""
    u, initial = np.asarray(u, dtype=float), np.asarray(initial, dtype=float)
    check((family, lag) in GRID and u.ndim >= 1 and u.shape[-1] == 12
          and initial.shape == u.shape[:-1] and np.isfinite(u).all() and np.isfinite(initial).all(),
          "Use a declared model, twelve commands and one measured starting closure.")
    pad = np.broadcast_to(initial[..., None], (*initial.shape, lag-1))
    history = np.concatenate((pad, u), axis=-1)
    rows = np.lib.stride_tricks.sliding_window_view(history, lag, axis=-1).reshape(-1, lag)
    columns = np.column_stack((np.ones(len(rows)), rows))
    if family != "linear":
        columns = np.column_stack((columns, np.abs(np.diff(rows, axis=1))))
    if family == "quadratic":
        i, j = np.triu_indices(columns.shape[1]-1)
        columns = np.column_stack((columns, columns[:, i+1]*columns[:, j+1]))
    return columns


def fit(x, ordinary, family, lag):
    """Use only the ordinary response to each of the five training commands."""
    check(ordinary.shape == (len(x.past), 5, 12, 4) and np.isfinite(ordinary).all(),
          "Expected one ordinary response per fitting movement.")
    a = design(*sensor.inputs(x, nominal=True), family, lag)
    w = np.linalg.solve(a.T@a + RIDGE*np.eye(a.shape[1]), a.T@ordinary[..., 3].ravel())
    return dict(family=family, lag=lag, coefficients=w.tolist(), parameters=len(w))


def predict(x, model):
    u, initial = sensor.inputs(x)
    a = design(u, initial, model["family"], model["lag"])
    closure = (a @ np.asarray(model["coefficients"])).reshape(u.shape).clip(0., 1.)
    result = np.empty((len(u), 3, 4, 5, 12, 4))
    result[..., :3] = sensor.geometry(x)[:, :, None]
    result[..., 3] = closure[:, None]
    return result.reshape(len(u), 12, 5, 12, 4)


def select(train, ordinary, validation, observed):
    """Minimize validation width MAE across mechanisms, movements and ticks."""
    check(len(train.past) == 120 and len(validation.past) == 16
          and observed.shape == (16, 12, 5, 12, 4), "Use the fitting and selection panels.")
    records = []
    for family, lag in GRID:
        model = fit(train, ordinary, family, lag)
        err = 85.*np.abs(predict(validation, model)[..., 3] - observed[..., 3])
        records.append(dict(family=family, lag=lag, parameters=model["parameters"],
                            mae_mm=float(err.mean()), by_movement_mm=err.mean((0, 1, 3)).tolist()))
    best = min(records, key=lambda r: r["mae_mm"])
    return fit(train, ordinary, best["family"], best["lag"]), records


def _interval(samples):
    return np.quantile(samples, [.025, .975]).tolist()


def errors(y, forecasts, tasks):
    """Compare each true-condition prediction on precisely the same observations."""
    rng = np.random.default_rng(SEED)
    target, samples = stratified(tasks, DRAW_COUNT, rng)
    err = {k: 85.*np.abs(v[..., 3]-y[..., 3]) for k, v in forecasts.items()}
    tables = {}
    for name, e in err.items():
        check(e.shape == (54, 12, 5, 12) and np.isfinite(e).all(), "Expected the full development table.")
        table = dict(condition_by_movement_mm=e.mean((0, 3)).tolist(),
                     by_task_mm={str(t): float(e[tasks == t].mean()) for t in np.unique(tasks)}, groups={})
        for key, indices in GROUPS.items():
            z = e[:, :, indices]
            reduction = (err["gru"][:, :, indices]-z).mean((1, 2, 3))
            table["groups"][key] = dict(
                mae_mm=float(z.mean()), rmse_mm=float(np.sqrt((z*z).mean())),
                p95_mm=float(np.quantile(z, .95)), max_mm=float(z.max()),
                mean_reduction_vs_gru_mm=float(target @ reduction),
                reduction_interval_mm=_interval(samples @ reduction))
        tables[name] = table
    return tables


def choices(observed, forecast, sigma, pair, clean):
    """Use the exact noise stream, probes, assignment prior and MAP rule."""
    first, second = evidence.sample_scores(observed, forecast, sigma, evidence.SEED+1, clean=clean)
    scores = dict(original=first[..., 0, :], close_open=first[..., 1, :],
                  fixed_pair=first[..., pair[0], :]+second[..., pair[1], :])
    return {name: (evidence.local_accuracy(score), evidence.decisions(score)["combined"])
            for name, score in scores.items()}


def _draws(tasks):
    rng = np.random.default_rng(SEED)
    left, right = (stratified(np.zeros(12), DRAW_COUNT, rng)[1] for _ in range(2))
    pairs = (left[:, :, None]*right[:, None]).reshape(DRAW_COUNT, 144)
    return pairs, stratified(tasks, DRAW_COUNT, rng)[1]


def _effect(p, mask, y, draws):
    weights = np.einsum("ijcak,ca->ijck", p, mask)/mask.sum()
    per_layout = weights.reshape(144, -1) @ y.reshape(len(y), -1).T
    left, right = draws
    samples = ((left @ per_layout)*right).sum(1)
    return dict(mean=float(per_layout.mean()), interval=_interval(samples))


def decisions(views, saved, trials):
    """Evaluate inference accuracy and the corresponding recorded task outcomes."""
    draws = _draws(trials["task"])
    masks = outcomes.assignment_masks()
    y = trials["success"].astype(float)
    result = {}
    for probe, key in PROBES.items():
        actions = {name: val[probe][1] for name, val in views.items()}
        np.testing.assert_array_equal(actions["gru"], saved[key])
        if probe == "close_open":
            for model in ("linear", "physical"):
                np.testing.assert_array_equal(actions[model], saved[model])
        accuracy = evidence.accuracy(actions)
        outcome = {}
        for model, prob in actions.items():
            cells = {}
            for subset, mask in masks.items():
                value = _effect(prob, mask, y, draws)
                value.update(expected_successes=value["mean"]*len(y)*int(mask.sum())/8.,
                             gain_vs_gru=_effect(prob-actions["gru"], mask, y, draws))
                cells[subset] = value
            outcome[model] = dict(local_accuracy=views[model][probe][0], recognition=accuracy[model],
                                  same_decisions_as_gru=bool(np.array_equal(prob, actions["gru"])),
                                  behavior=cells)
        result[probe] = outcome
    return result


def _save(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def run(root, dest):
    """Write one selection record and one post hoc report under a new directory."""
    torch.set_num_threads(1)
    locked, runs, model = root/"drive-locked", root/"runs", root/"drive-fit-sensor"
    panel = runs/"opening-probe-v1"
    info = json.loads((locked/"locked.json").read_text())
    check(__debug__ and sha(locked/"locked.json") == LOCK and info["source"] == sha(panel/"complete.json")
          and info["model"] == sha(model/"model.json")
          and info["code"] == {k: sha(Path(__file__).with_name(k)) for k in PROGRAMS},
          "The original drive lock, code, opening panel or fitted model changed.")
    train, ordinary, _ = sensor.read(panel, "fit")
    val, observed, _ = sensor.read(panel, "select")
    selected, grid = select(train, ordinary, val, observed)
    poly_scale = evidence.scales(predict(train, selected), ordinary)
    code = {name: sha(Path(__file__).with_name(name)) for name in
            ("drive_polynomial.py", "drive_outcomes.py", "score_drive.py", "paired_layouts.py")}
    selection = dict(date=DATE, status="post hoc", locked=LOCK, code=code, ridge=RIDGE,
                     movements=list(LABELS), fit_layouts=120, selection_layouts=16,
                     criterion="Minimum validation width MAE over all conditions, movements and ticks.",
                     grid=grid, selected=selected, sigma_mm=poly_scale.tolist())
    dest.mkdir(parents=True, exist_ok=False)
    _save(dest/"selection.json", selection)

    # Preserve the locked predictions for every comparator.
    forecasts, noisy, clean = distributions(locked, info)
    future = proposals(runs, info["targets"])
    forecasts["polynomial"] = predict(future, selected)
    reference = predict(future, fit(train, ordinary, "linear", 12))
    np.testing.assert_allclose(reference, forecasts["linear"], atol=1e-10, rtol=0.)
    y, measurement = measured(runs, info)
    tasks = np.array([r["task"] for r in info["targets"]])
    trials = outcomes.load_trials([runs/f"drive-test-{d}-v1" for d in (0, 2, 4)])
    check(np.all(trials["role"] == "test") and len(tasks) == 54 and
          set(zip(trials["scene"], trials["task"])) == {(r["scene"], r["task"]) for r in info["targets"]},
          "Unexpected target layout identities.")
    practice, response, rows = sensor.read(panel, "practice")
    check([r["scene"] for r in rows] == info["sources"], "Changed source order.")
    source_pred = sensor.predict(practice, *sensor.load(model))
    source_pred["polynomial"] = predict(practice, selected)
    sigma = {**{k: np.asarray(v) for k, v in info["sigma"].items()}, "polynomial": poly_scale}
    result = dict(date=DATE, status="post hoc", selection=sha(dest/"selection.json"), locked=LOCK,
                  sensor_panel=measurement, behavior_panels=trials["hashes"]["runs"],
                  seed=SEED, bootstrap_draws=DRAW_COUNT, noise_seed=evidence.SEED+1,
                  noisy_repeats=evidence.REPS, fixed_pair=info["pair"], movements=list(LABELS),
                  conditions=[[d, *rates] for d, rates in HYPOTHESES],
                  forecast=errors(y, forecasts, tasks), probes={})
    for key, saved in (("noisy", noisy), ("clean", clean)):
        views = {k: choices(response, v, sigma[k], info["pair"], key == "clean")
                 for k, v in source_pred.items()}
        result["probes"][key] = decisions(views, saved, trials)
    _save(dest/"complete.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory containing runs, drive-locked and drive-fit-sensor")
    parser.add_argument("dest", type=Path)
    run(**vars(parser.parse_args()))
