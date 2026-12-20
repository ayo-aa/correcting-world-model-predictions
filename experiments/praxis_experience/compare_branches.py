"""Verify the crossed draws and export one row per within-history comparison."""
import argparse
import csv
from itertools import product
import json
from pathlib import Path

import numpy as np

from cross_score import COLUMNS, PAIRS, effects, filename, sha, split, verification


def verify_grid(names):
    grid = set(product(split.task_order(), split.SEEDS, split.CALLS))
    if set(names) != grid or len(names) != len(grid):
        raise ValueError("Expected one entry for each task, layout and call")


def compare(data, key, physical, moments):
    task, scene, call = key
    i = 0
    for factor, pairs in PAIRS.items():
        for a, b in pairs:
            result = effects(data, a, b)
            np.testing.assert_allclose(result, physical[i], rtol=1.e-6, atol=1.e-8)
            values = dict(zip(COLUMNS, result, strict=True))
            status = data["success"][[a, b]]
            # Compute matching scores from the stored sums over frames and views.
            pre, post = np.sign(moments[i, ..., 2].sum(axis=(1, 2))).astype(int)
            yield dict(task=str(task), scene=int(scene), call=int(call), factor=factor,
                       left=a, right=b, same_latent=int(values["latent_same"]),
                       same_video=int(values["video_same"]), same_command=int(values["command_same"]),
                       same_final_state=int(values["final_same"]),
                       gripper_path_mm=values["pinch_mm"], gripper_end_mm=values["pinch_final_mm"],
                       object_path_mm=values["object_mm"], object_end_mm=values["object_final_mm"],
                       different_status=int(values["status_changed"]),
                       different_end_status=int(status[0, -1] != status[1, -1]),
                       pre_alignment=pre, post_alignment=post)
            i += 1


def rows(raw, scores):
    plan = json.loads((scores / "analysis.json").read_text())
    if plan["axes"] != list(COLUMNS) or plan["code"] != sha(Path(__file__).with_name("cross_score.py")):
        raise ValueError("The archived analysis uses a different scoring procedure")
    with np.load(scores / "measures.npz", allow_pickle=False) as d:
        names = list(zip(d["task"], d["scene"], d["call"], strict=True))
        verify_grid(names)
        physics, moments = d["physical"], d["moments"]
    for key, physical, products in zip(names, physics, moments, strict=True):
        path = raw / filename(*key)
        with np.load(scores / "stats" / path.name, allow_pickle=False) as cache:
            if sha(path) != cache["source"].item():
                raise ValueError(f"Recording changed after analysis for {path.name}")
            np.testing.assert_array_equal(products, cache["moments"])
        with np.load(path, allow_pickle=False) as source:
            data = dict(source)
        metadata = json.loads(data["metadata"].item())
        verification(data, metadata, path, plan["sampling"])
        if np.any(data["ik"]) or np.any(data["bad_row"]):
            raise ValueError(f"Invalid physical execution in {path.name}")
        yield from compare(data, key, physical, products)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("scores", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run with Python assertions enabled for the recording checks")
    results = list(rows(args.raw, args.scores))
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
