"""Verify frozen drive trials and score reuse across two independently sampled sources.

A decision distribution integrates sensor repeats at a fixed source pair,
condition and assignment. Each paired bootstrap draw resamples the lift set,
the tray set and the target layouts within task. Unknown joint frequencies
of two randomized action choices give bounds on paired rescues and harms.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import drive_trials as trials_io
from drive_trials import CANDIDATES, DELAYS, HERE, REGIMES, SWITCH, WINDOW, require, sha
from paired_layouts import stratified
import timing_replay as replay


FIELDS = ("success", "confirmed", "late", "continuous", "target_mm", "object_mm", "pinch_mm")
REFERENCES = ("original", "robust", "fixed", "physical", "recent", "whole", "fixed_pair")
SHAPE = (12, 12, 12, 8, 13)
PROGRAMS = ("drive_control.py", "drive_response.py", "timing_replay.py", "contact_panel.py",
            "contact_tape.py", "contact_scenes.py", "collect_response.py", "local_branches.py",
            "grip_replay.py", "praxis_factorial.py", "response_design.py")


def assignment_masks():
    """Use bit zero for arm lag, bit one for slow closing and bit two for slow opening."""
    changes = np.array([int(d != 0) | (r << 1) for d, r in CANDIDATES[:-1]])[:, None]
    second = changes & np.arange(8)[None]
    return dict(all=np.ones((12, 8), dtype=bool),
                recombination=(second != 0) & (second != changes))


def _manifest(folder, metadata, programs):
    path = folder / "complete.json"
    report = json.loads(path.read_text())
    delay, regimes = report["delay"], report["regimes"]
    trials_io._settings(delay, regimes)
    require(report["format"] == trials_io.FORMAT and report["switch"] == SWITCH
            and report["window"] == WINDOW and report["robust"] == 12
            and report["code"] == sha(HERE / "drive_trials.py") and report["programs"] == programs,
            "The drive collector, filter or dependencies changed.")
    require(report["panel_name"] in replay.PANELS and report["settings"] == replay.SETTINGS_SHA
            and report["source"] == sha(folder.parent / "contact-scenes-v1/complete.json")
            and report["panel"] == sha(folder.parent / report["panel_name"] / "complete.json"),
            "The panel, archived commands or simulator settings changed.")
    np.testing.assert_array_equal(report["candidates"], CANDIDATES)
    np.testing.assert_array_equal(report["rates"], [REGIMES[r] for r in regimes])
    for key in ("source", "panel", "panel_name", "settings", "versions", "code"):
        require(metadata.setdefault(key, report[key]) == report[key], f"Inconsistent trial metadata for {key}.")
    rows = report["rows"]
    require(len(rows) == report["layouts"] == len({r["scene"] for r in rows})
            and all(report[k] == sum(r[k] for r in rows) for k in ("branches", "contacts", "steps"))
            and report["nominal_verified"] == (len(rows) if delay == 0 and 0 in regimes else 0),
            "Missing, duplicate or incomplete drive records.")
    return report, sha(path)


def _check_followup(data, remaining):
    hit = data["success_tick"]
    require(np.issubdtype(hit.dtype, np.integer) and np.all((hit >= -1) & (hit <= SWITCH + remaining)),
            "Invalid absolute hit times.")
    success = hit >= 0
    available = success & (hit + 15 <= SWITCH + remaining)
    np.testing.assert_array_equal(data["success"], success)
    np.testing.assert_array_equal(data["late_success"], success & ~available)
    for key in ("retained", "continuous_retention"):
        require(np.isin(data[key], [-1, 0, 1]).all() and np.array_equal(data[key] >= 0, available),
                "Retention status conflicts with the available follow-up.")
    conditions = data["conditions"]
    require(conditions.shape == (*hit.shape, remaining) and conditions.dtype == np.bool_,
            "The task predicate timeline is incomplete.")
    np.testing.assert_array_equal(conditions[..., -1], data["final_condition"])
    i, j = np.where(available & (hit > SWITCH))
    ticks = hit[i, j, None] - SWITCH - 1 + np.arange(16)
    after = conditions[i[:, None], j[:, None], ticks]
    np.testing.assert_array_equal(data["retained"][i, j], after[:, -1])
    np.testing.assert_array_equal(data["continuous_retention"][i, j], after.all(1))


def _verify(data, row, report, source, requested):
    meta, u, first, panel = source
    delay, regimes = report["delay"], report["regimes"]
    shape = (len(regimes), len(CANDIDATES))
    remaining = len(u) - SWITCH
    valid = np.arange(WINDOW) < (len(u) - first if first is not None else 0)
    nominal = delay == 0 and 0 in regimes
    require(row["first"] == first and row["valid_ticks"] == int(valid.sum())
            and row["branches"] == np.prod(shape) and row["steps"] == remaining * row["branches"]
            and row["nominal_verified"] is (True if nominal else None),
            "The intervention clock or candidate count changed.")
    identity = dict(scene=meta["scene"], task=meta["task"], role=meta["role"], panel=row["panel"],
                    source=row["source"], switch=SWITCH, original_steps=len(u), remaining=remaining)
    require(all(row[k] == v == data[k].item() for k, v in identity.items())
            and data["source_file"].item() == row["file"] and data["delay"].item() == delay
            and data["target"].item() == row["target"] and 0 <= row["target"] < len(panel["size"])
            and data["first"].item() == (first if first is not None else -1), "Trial identities differ.")
    for key, expected in (("rates", report["rates"]), ("regimes", regimes), ("candidates", CANDIDATES),
                          ("valid", valid), ("size", panel["size"].astype("f4")), ("requested_grip", requested)):
        np.testing.assert_array_equal(data[key], expected, err_msg=f"Drive trial mismatch for {key}.")
    delivered = data["delivered_grip"]
    require(delivered.shape == (*shape, remaining) and np.isfinite(delivered).all(), "Incomplete drive output.")
    # Replay one continuous scalar filter per candidate, including all twelve-tick boundaries.
    for i, regime in enumerate(regimes):
        for k, commands in enumerate(requested):
            expected = trials_io.drive_response.filter_commands(float(u[SWITCH-1, 12]), commands, REGIMES[regime])
            np.testing.assert_array_equal(delivered[i, k], expected)
    for key in ("success", "success_tick", "late_success", "retained", "continuous_retention",
                "final_condition", "target_mm", "object_mm", "pinch_mm", "grip_mae", "checked"):
        require(data[key].shape == shape and np.isfinite(data[key]).all(), f"Invalid branch matrix {key}.")
    require(int(data["checked"].sum()) == row["contacts"] and all(np.all(data[k] >= 0) for k in
            ("target_mm", "object_mm", "pinch_mm", "grip_mae", "checked")), "Invalid trial measurements.")
    _check_followup(data, remaining)
    if nominal:
        idx = (regimes.index(0), 0)
        hit = meta["summary"]["success_tick"]
        require(data["success_tick"][idx] == (-1 if hit is None else hit) and all(data[k][idx] == 0.
                for k in ("target_mm", "object_mm", "pinch_mm", "grip_mae", "net_momentum_difference_ns")),
                "The uncorrected nominal trajectory differs from the source.")
        for measured, original in (("pinch", "original_pinch"), ("target_position", "original_target"),
                                   ("grip", "original_grip")):
            np.testing.assert_array_equal(data[measured][idx], data[original])


def load_trials(dirs):
    """Load one panel from nonoverlapping regime shards under its original runs directory."""
    folders = [Path(p) for p in dirs]
    require(folders and len({p.name for p in folders}) == len(folders), "Supply distinct trial directories.")
    programs = {k: sha(HERE / k) for k in PROGRAMS}
    hashes = dict(programs=programs, runs={})
    batches, seen = [], set()
    for folder in folders:
        report, digest = _manifest(folder, hashes, programs)
        hashes["runs"][folder.name] = digest
        cols = [4 * DELAYS.index(report["delay"]) + r for r in report["regimes"]]
        require(seen.isdisjoint(cols), "The trial directories overlap.")
        seen.update(cols)
        batches.append((folder, report, cols))
    require(seen == set(range(12)), "Expected all twelve physical conditions.")
    runs = folders[0].parent
    jobs = replay._jobs(runs, runs / hashes["panel_name"])
    require(all(len(info["rows"]) == len(jobs) for _, info, _ in batches), "The layout count changed.")
    result = {k: np.empty((len(jobs), 12, 13), dtype=bool if k in FIELDS[:4] else float) for k in FIELDS}
    identities = []
    for n, (src, panel) in enumerate(jobs):
        meta, u, _, _, z = replay._inputs(src, panel)
        require(meta["role"] in replay.PANELS[hashes["panel_name"]], "A layout is in the wrong split.")
        identities.append((meta["scene"], meta["task"], meta["role"]))
        expected = trials_io._candidates(u)[:, :, 12]
        source = meta, u, replay.trigger(z), z
        panel_hash = sha(panel)
        for folder, report, cols in batches:
            row = report["rows"][n]
            path = folder / src.name
            require(row["file"] == src.name and row["source"] == str(z["source"])
                    and row["panel"] == panel_hash and row["sha"] == sha(path),
                    f"A source or drive artifact changed for {src.name}.")
            with np.load(path, allow_pickle=False) as f:
                data = dict(f)
            _verify(data, row, report, source, expected)
            for key in ("success", "target_mm", "object_mm", "pinch_mm"):
                result[key][n, cols] = data[key]
            result["confirmed"][n, cols] = data["retained"] == 1
            result["continuous"][n, cols] = data["continuous_retention"] == 1
            result["late"][n, cols] = data["late_success"]
    result.update({k: np.asarray(v) for k, v in zip(("scene", "task", "role"), zip(*identities), strict=True)})
    result["hashes"] = hashes
    return result


def fixed_choice(trials):
    """Select a single offset on the sixteen tray validation layouts. Ties go to the smallest index."""
    roles, tasks = np.asarray(trials["role"]), np.asarray(trials["task"])
    selected = roles == "select"
    require(selected.sum() == 16 and np.all(tasks[selected] == "cube_in_tray")
            and np.isin(roles, ("fit", "select")).all(), "Use the sixteen validation tray layouts.")
    y = np.asarray(trials["success"])[selected]
    require(y.shape == (16, 12, 13) and np.isin(y, [0, 1]).all(), "Invalid tray outcomes.")
    return int(y.sum((0, 1)).argmax())


def _policies(decisions):
    values = {}
    for name, value in decisions.items():
        p = np.asarray(value, dtype=float)
        require(p.shape == SHAPE and np.isfinite(p).all() and p.min() >= 0. and p.max() <= 1.
                and np.allclose(p.sum(-1), 1., rtol=1.e-6), f"Invalid decision probabilities for {name}.")
        values[name] = (p / p.sum(-1, keepdims=True)).reshape(144, 12, 8, 13)
    for name, k in [("original", 0), ("robust", 12), *((f"fixed_{j}", j) for j in range(13))]:
        if name in values:
            require(np.all(values[name][..., k] == 1.), f"Unexpected fixed action for {name}.")
        values[name] = np.broadcast_to(np.eye(13)[k], (144, 12, 8, 13))
    if "fixed" in values:
        p = values["fixed"]
        require(np.all(p[..., p[0, 0, 0].argmax()] == 1.), "The validation-selected control must be constant.")
    if "given_condition" not in values:
        values["given_condition"] = np.broadcast_to(np.eye(13)[:12, None], (144, 12, 8, 13))
    return values


def _interval(x):
    lo, hi = np.quantile(x, [.025, .975])
    return [float(v) if abs(v) > 1.e-14 else 0. for v in (lo, hi)]


def _count(value):
    return float(round(value)) if abs(value - round(value)) < 1.e-10 else float(value)


class _Bootstrap:
    """Integrate probabilities before resampling each source axis and the target axis."""

    def __init__(self, arrays, tasks, seed, draws):
        rng = np.random.default_rng(seed)
        left, right = (stratified(np.zeros(12), draws, rng)[1] for _ in range(2))
        self.pair_weights = (left[:, :, None] * right[:, None]).reshape(draws, 144)
        self.target, target_weights = stratified(tasks, draws, rng)
        self.by_task = {str(k): np.flatnonzero(tasks == k) for k in np.unique(tasks)}
        self.arrays = arrays
        # Project targets once. The largest shared array has seven endpoints,
        # 20,000 draws and 156 condition-action cells.
        self.projected = target_weights @ arrays.reshape(len(FIELDS), len(tasks), -1)

    def summarize(self, p, mask, cases):
        weights = np.einsum("rdak,da->rdk", p, mask) / mask.sum()
        average = weights.mean(0)
        values = np.einsum("fndk,dk->fn", self.arrays, average)
        mean = values @ self.target
        if np.all(weights == weights[:1]):
            samples = np.einsum("fbi,i->fb", self.projected, weights[0].reshape(-1))
        else:
            projected = self.pair_weights @ weights.reshape(144, -1)
            samples = np.einsum("fbi,bi->fb", self.projected, projected)
        metrics = {k: dict(mean=float(mean[i]), interval=_interval(samples[i]),
                           by_task={name: float(values[i, ids].mean()) for name, ids in self.by_task.items()})
                   for i, k in enumerate(FIELDS)}
        rates = np.einsum("n,ndk,dk->d", self.target, self.arrays[0], average)
        by_condition = [float(v * mask.sum() / m) if m else None for v, m in zip(rates, mask.sum(1))]
        success, confirmed, late, continuous, target, obj, pinch = map(float, mean)
        entry = dict(success_rate=success, expected_successes=_count(success * cases),
                     interval=metrics["success"]["interval"], by_task=metrics["success"]["by_task"],
                     by_condition=by_condition, confirmed_rate=confirmed, late_rate=late,
                     continuous_rate=continuous, target_mm=target, object_mm=obj, pinch_mm=pinch,
                     confirmed_bounds=[confirmed, confirmed + late], continuous_bounds=[continuous, continuous + late],
                     endpoints=metrics, paired={})
        return entry, samples


def _conditional(p, y):
    """Keep source pairs and assignments separate when bounding rescues and harms."""
    return np.einsum("rdak,ndk->rdan", p, y)


def _events(a, b, target):
    # A deterministic control identifies both event counts exactly.
    lower = np.maximum(a - b, 0.).mean(0) @ target
    upper = np.minimum(a, 1. - b).mean(0) @ target
    return lower, upper


def _paired(item, ref, samples, control, bounds, mask, cases):
    net = item["success_rate"] - ref["success_rate"]
    lo, hi = [float(v[mask].mean()) for v in bounds]
    require(lo >= -1.e-9 and hi >= lo - 1.e-9 and lo >= net - 1.e-9, "Inconsistent paired event bounds.")
    exact = hi - lo < 1.e-12
    wins = [_count(max(0., v) * cases) for v in (lo, hi)]
    harms = [_count(max(0., v - net) * cases) for v in (lo, hi)]
    delta = samples - control
    return dict(mean=float(net), interval=_interval(delta[0]), net=_count(net * cases),
                by_task={name: value - ref["by_task"][name] for name, value in item["by_task"].items()},
                rescues=wins[0] if exact else None, harms=harms[0] if exact else None,
                rescue_bounds=wins, harm_bounds=harms,
                endpoints={k: dict(mean=item["endpoints"][k]["mean"] - ref["endpoints"][k]["mean"],
                                   interval=_interval(delta[i])) for i, k in enumerate(FIELDS) if i})


def evaluate(trials, decisions, seed=622765, draws=20000):
    """Score methods on the full grid and on assignments splitting active changes across sources."""
    tasks = np.asarray(trials["task"], dtype=str)
    n = len(tasks)
    arrays = np.stack([np.asarray(trials[k], dtype=float) for k in FIELDS])
    require(n > 0 and tasks.shape == (n,) and arrays.shape == (len(FIELDS), n, 12, 13)
            and np.isfinite(arrays).all() and np.isin(arrays[:4], [0, 1]).all()
            and np.all(arrays[1] + arrays[2] <= arrays[0]) and np.all(arrays[3] <= arrays[1])
            and np.all(arrays[4:] >= 0.), "Invalid outcome arrays.")
    require(isinstance(draws, (int, np.integer)) and draws > 0, "Supply a positive bootstrap draw count.")
    if "scene" in trials:
        require(len(np.unique(trials["scene"])) == n, "Repeated target layouts.")
    if "role" in trials:
        require(len(np.unique(trials["role"])) == 1, "Score a single target split at a time.")
    methods = _policies(decisions)
    masks = assignment_masks()
    boot = _Bootstrap(arrays, tasks, seed, draws)
    controls = {k: _conditional(methods[k], arrays[0]) for k in REFERENCES if k in methods}
    report = dict(format="drive-outcomes-v1", seed=int(seed), draws=int(draws), layouts=n,
                  source_layouts=[12, 12], task_counts={k: len(ids) for k, ids in boot.by_task.items()},
                  conditions=[list(pair) for pair in CANDIDATES[:-1]], hashes=trials.get("hashes", {}),
                  notes=["Each assignment has weight one eighth. Counts integrate over source pairs and sensor noise.",
                         "The recombination subset keeps assignments with active changes on both sources.",
                         "Paired means and intervals give differences in rates. Rescue and harm bounds give counts.",
                         "Unobserved joint choices give bounds. Deterministic controls identify exact event counts.",
                         "Confirmation checks the predicate one second after success. Late successes lack follow-up.",
                         "The error metrics use the original undisturbed trajectory at the same ticks."])
    comparison_samples = {}
    for group, mask in masks.items():
        cases = n * int(mask.sum()) // 8
        summary = dict(cases=cases, assignment_cases=n * int(mask.sum()), assignments=int(mask.sum()),
                       assignments_per_condition=mask.sum(1).tolist(), methods={})
        comparison_samples[group] = {}
        for name in controls:
            entry, samples = boot.summarize(methods[name], mask, cases)
            summary["methods"][name] = entry
            comparison_samples[group][name] = samples
        report[group] = summary
    for name, p in methods.items():
        outcome = controls[name] if name in controls else _conditional(p, arrays[0])
        bounds = {k: _events(outcome, other, boot.target) for k, other in controls.items() if k != name}
        for group, mask in masks.items():
            summary = report[group]
            cases = summary["cases"]
            if name in controls:
                entry, samples = summary["methods"][name], comparison_samples[group][name]
            else:
                entry, samples = boot.summarize(p, mask, cases)
                summary["methods"][name] = entry
            entry["paired"] = {k: _paired(entry, summary["methods"][k], samples, comparison_samples[group][k],
                                           event, mask, cases) for k, event in bounds.items()}
    for group, mask in masks.items():
        summary = report[group]
        fixed = [summary["methods"][f"fixed_{i}"]["success_rate"] for i in range(13)]
        best = int(np.argmax(fixed))
        summary.update(fixed_rates=fixed, best_fixed=best, best_fixed_rate=fixed[best],
                       oracle_rate=float(boot.target @ (arrays[0].max(2) @ mask.sum(1)) / mask.sum()))
    return report
