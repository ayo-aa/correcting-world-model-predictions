"""Compare two complete Praxis recordings at the same 88 simulator starts."""
import argparse
import csv
from itertools import product
import json
from pathlib import Path

import numpy as np

TASKS = ("peg_in_hole_6mm", "stack_three_blocks")
SPLITS = {"pilot": range(2000, 2004), "train": range(2100, 2132), "eval": range(2200, 2208)}
START = ("start", "hand0", "object0")


def read_episode(folder, task, scene, split, offset):
    name = f"{task}-{scene}"
    with np.load(folder / f"{name}.npz", allow_pickle=False) as data:
        row = json.loads(data["metadata"].item())
        if (row["name"], row["task"], row["scene"], row["split"], row["offset"]) != (
                name, task, scene, split, offset):
            raise ValueError(f"Unexpected recording for {name} at offset {offset}")
        if (not row["passed"] or row["maximum_error"] != 0 or row["first_drift"] is not None
                or not row["success_match"] or row["first_success"] != row["original_success_tick"]
                or row["success"] != (row["first_success"] is not None)):
            raise ValueError(f"Replay differs from the original recording for {name}")
        if not str(row["job"]).isdecimal() or not row["gpu"].strip():
            raise ValueError(f"Missing job or device for {name}")
        calls, seeds = data["call"], data["seed"]
        if (len(calls) != row["eligible"] or not len(calls) or calls[0] != 0
                or data["tick"][0] != 0 or np.any(np.diff(calls) <= 0)
                or calls[-1] >= row["calls"] or not np.array_equal(seeds, 1000*scene + offset + calls)):
            raise ValueError(f"Invalid sampling history for {name}")
        return row, tuple(data[key][0] for key in START)


def compare(original, repeat):
    for task, (split, scenes) in product(TASKS, SPLITS.items()):
        for scene in scenes:
            a, first = read_episode(original, task, scene, split, 0)
            b, second = read_episode(repeat, task, scene, split, 101)
            for key, x, y in zip(START, first, second, strict=True):
                if not np.array_equal(x, y, equal_nan=True):
                    raise ValueError(f"Different {key} for {task}-{scene}")
            if a["names"] != b["names"]:
                raise ValueError(f"Object identities changed for {task}-{scene}")
            yield dict(task=task, scene=scene, split=split,
                       first_job=a["job"], first_gpu=a["gpu"], repeat_job=b["job"], repeat_gpu=b["gpu"],
                       first_success=int(a["success"]), repeat_success=int(b["success"]),
                       first_ticks=a["ticks"], repeat_ticks=b["ticks"],
                       first_calls=a["calls"], repeat_calls=b["calls"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("repeat", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = list(compare(args.original, args.repeat))
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
