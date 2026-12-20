"""Report timing transfer per target decision and lead choice per source example."""
import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np

from timing_transfer_score import DELAYS, LEADS, METHODS, METRICS, NEW_TASKS, SEEDS, TASKS, split

PREDICTORS = ("last", "prior", "original", "linear", "shared", "direct", "held_shared", "held_linear",
              "scale_only", "held_only")
CONTROL = ("last", "shared", "direct", "held_shared")


def validate(data):
    expected = list(product(NEW_TASKS, split.SEEDS, split.CALLS))
    for key, labels in (("tasks", NEW_TASKS), ("fields", METRICS), ("methods", METHODS),
                        ("delays", DELAYS)):
        np.testing.assert_array_equal(data[key], labels, err_msg=key)
    keys = list(zip(data["task"], data["scene"], data["call"], strict=True))
    if keys != expected:
        raise ValueError("Unexpected order or membership of target decisions")
    shape = (len(TASKS) * len(SEEDS), len(DELAYS), len(METHODS), 8)
    scores, choices, outcomes = data["metrics"], data["leads"], data["outcomes"]
    for name, values, size in (
            ("metrics", scores, (*shape, len(keys), len(METRICS))),
            ("leads", choices, shape),
            ("outcomes", outcomes, (len(keys), len(DELAYS), len(LEADS), 7))):
        if values.shape != size or not np.isfinite(values).all():
            raise ValueError(f"Invalid shape or values in {name}")
    if choices.dtype.kind not in "iu" or not np.isin(choices, LEADS).all():
        raise ValueError("Invalid lead")
    if not np.isin(outcomes[..., -3:], (0, 1)).all() or (scores[..., :7] < -1.e-5).any():
        raise ValueError("Invalid event flag or distance")
    # Check every control score against the recorded branch for its actual lead.
    raw = outcomes[np.arange(len(keys)), np.arange(len(DELAYS))[None, :, None, None, None],
                   choices[..., None]]
    np.testing.assert_array_equal(raw, scores[..., 3:])
    if np.any(choices[:, :, METHODS.index("last")]):
        raise ValueError("The uncorrected baseline advances a command")
    means = scores.mean((0, 3))
    grouped = means.reshape(*means.shape[:2], len(NEW_TASKS), -1, len(METRICS)).mean(3)
    np.testing.assert_allclose(grouped, data["taskwise"], rtol=1.e-7, atol=1.e-9)
    return keys, means, choices


def decisions(keys, means):
    for d, delay in enumerate(DELAYS):
        for i, (task, scene, call) in enumerate(keys):
            row = dict(task=task, scene=scene, call=call, delay=delay)
            for method in PREDICTORS:
                values = means[d, METHODS.index(method), i]
                row[f"{method}_endpoint_mm"] = values[0]
                if method in CONTROL:
                    row[f"{method}_effect_mm"] = values[1]
                    row[f"{method}_regret_mm"] = values[2]
                    row[f"{method}_hand_end_mm"] = values[4]
                    row[f"{method}_object_end_mm"] = values[6]
                    row[f"{method}_event_rate"] = values[7]
            yield row


def leads(choices):
    for fit, (source, seed) in enumerate(product(TASKS, SEEDS)):
        for d, delay in enumerate(DELAYS):
            for s, scene in enumerate(range(2200, 2208)):
                row = dict(source=source, scene=scene, fit_seed=seed, delay=delay)
                row.update(zip(METHODS, choices[fit, d, :, s], strict=True))
                yield row


def write(path, rows):
    first = next(rows)
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=first.keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paired", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with np.load(args.paired, allow_pickle=False) as data:
        keys, means, choices = validate(data)
    args.output.mkdir(parents=True, exist_ok=True)
    if any((args.output / name).exists() for name in ("delays.csv", "leads.csv")):
        parser.error("Choose a directory without existing delay or lead tables")
    write(args.output / "delays.csv", decisions(keys, means))
    write(args.output / "leads.csv", leads(choices))


if __name__ == "__main__":
    main()
