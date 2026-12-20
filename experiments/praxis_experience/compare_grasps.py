"""Separate the first 21 Praxis commands from the 15 scripted lift commands."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from compare_forecasts import match


def heights(meta, data, execution):
    config = meta["outcome_rules"]
    if (meta["task"] != "lift" or meta["target_id"] != "purple_block"
            or meta["forecast_phase"] != "pre" or meta["hz"] != 15 or meta["native_horizon"] != 21
            or config["lift_primary"] != "praxis-pick-color-block" or config["raise_distance"] != 0.1
            or meta["praxis_lift_threshold_m"] != .05 or meta["praxis_lift_hold_ticks"] != 4):
        raise ValueError("Expected the one-update pilot grasp protocol")
    trace = data["physics_trace"]
    names = meta["physics_trace_columns"]
    times = trace[:, names.index("time_s")]
    if not np.isfinite(trace).all() or (np.diff(times) <= 0).any():
        raise ValueError("Invalid physics trace")
    ticks = np.arange(1, 37)
    times_at_ticks = meta["native_start_time_s"] + ticks / meta["hz"]
    np.testing.assert_allclose(times_at_ticks[20], meta["native_end_time_s"], rtol=0, atol=1.e-8)
    indices = np.searchsorted(times, times_at_ticks - 1.e-8)
    if indices[-1] != len(times) - 1:
        raise ValueError("The trace must end at the final scripted command")
    np.testing.assert_allclose(times[indices], times_at_ticks, rtol=0, atol=1.e-8)
    positions = trace[indices][:, [names.index(f"target_{a}_m") for a in "xyz"]]
    np.testing.assert_allclose(positions[:20], data["target_xyz"][1:], rtol=0, atol=1.e-9)
    np.testing.assert_allclose(positions[20], data["final_native_target_xyz"], rtol=0, atol=1.e-9)
    height = positions[:, 2] - meta["block_rest_height_m"]["purple"]
    np.testing.assert_allclose(height[-1], meta["outcome"]["lift_m"], rtol=0, atol=1.e-9)
    np.testing.assert_allclose(positions[:, 2], trace[indices, names.index("purple_block_z_m")])
    for color, rest in meta["block_rest_height_m"].items():
        if color != "purple":
            label = "red_cube" if color == "red" else f"{color}_block"
            if (trace[indices, names.index(f"{label}_z_m")] - rest >= .05).any():
                raise ValueError("A distractor crossed the height threshold")
    held = 0
    passed = False
    for tick, value in zip(ticks, height, strict=True):
        held = held + 1 if value >= .05 else 0
        passed = passed or held >= 4
        yield dict(execution=execution, tick=tick, controller="praxis" if tick <= 21 else "script",
                   height_mm=1000 * value, consecutive_ticks_above_threshold=held, success=int(passed))
    if passed != meta["success"] or passed != meta["outcome"]["stock_lift"]:
        raise ValueError("The height and hold rule disagrees with the saved outcome")


def rows(pilot):
    records = []
    for path in ("0000/lift", "probe"):
        root = pilot / "work" / path / "raw"
        with np.load(root / "arrays.npz", allow_pickle=False) as source:
            records.append((json.loads((root / "metadata.json").read_text()), dict(source)))
    match(*records)
    revision = json.loads((pilot / "update-0001/metrics.json").read_text())["adapter_identity"]
    if records[0][0]["adapter_revision"] != "frozen" or records[1][0]["adapter_revision"] != revision:
        raise ValueError("Unexpected adapter revision")
    for execution, record in zip(("frozen", "updated"), records, strict=True):
        yield from heights(*record, execution)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    results = list(rows(args.pilot))
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
