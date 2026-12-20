"""Evaluate each forecast against fixed physical paths in the one-update pilot."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

RECORDS = {"lift": "0000/lift", "push": "0000/push", "probe": "probe"}
START = ("history_exterior_rgb", "history_raw_exterior", "history_wrist_rgb", "history_pose",
         "history_grip", "history_tick", "world_to_pixel", "query_xy_px", "initial_target_xyz",
         "scene_state", "scene_q_cmd", "sampling_video_rng", "sampling_action_rng",
         "sampling_text_embedding", "sampling_anchor", "sampling_proprio_all", "sampling_pose_now")


def validate(meta, data, decoder):
    if not (meta["target_id"] == meta["query_target_id"] == meta["label_target_id"]):
        raise ValueError("The tracked landmark and the scoring target must be identical")
    if meta["forecast_phase"] != "pre" or meta["split"] != "train" or meta["native_horizon"] != 21:
        raise ValueError("Expected a pre-command training sequence")
    for field in ("forecast_tick", "pre_tick", "executed_row", "command_tick"):
        np.testing.assert_array_equal(data[field], np.arange(21))
    np.testing.assert_array_equal(data["post_tick"], np.arange(1, 22))
    if not decoder["exact_replay"] or not data["executed_visible"].all():
        raise ValueError("Expected exact decoder replay and complete visibility")
    points = np.column_stack([data["target_xyz"], np.ones(21)]) @ data["world_to_pixel"].T
    if not np.isfinite(points).all() or (points[:, 2] <= 0).any():
        raise ValueError("Invalid projection")
    target = data["target_xy_px"]
    np.testing.assert_allclose(points[:, :2] / points[:, 2:], target, atol=1.e-8, rtol=0)
    np.testing.assert_allclose(data["query_xy_px"], target[0], atol=1.e-8, rtol=0)
    track = np.asarray(decoder["tracks"])
    if track.shape != (21, 2) or not np.isfinite(track).all():
        raise ValueError("Invalid model trajectory")
    # Recompute the decoder's normalized smooth L1 score in float32. A track
    # paired with another execution would yield an incorrect archived loss.
    scale = np.array(meta["image_hw"][::-1], dtype=np.float32) - 1
    delta = np.abs(track.astype("f4") / scale - target.astype("f4") / scale)
    loss = np.where(delta < 1, 0.5 * delta**2, delta - 0.5).mean()
    np.testing.assert_allclose(loss, decoder["loss"], rtol=2.e-5, atol=1.e-12)
    return track


def match(left, right):
    for k in ("base_checkpoint", "tracker_revision", "sampling_seed", "instruction", "start_id",
              "scene_revision", "target_id", "sampler_settings"):
        if left[0][k] != right[0][k]:
            raise ValueError(f"Different {k} for the two lift starts")
    for k in START:
        np.testing.assert_array_equal(left[1][k], right[1][k], err_msg=k)


def errors(meta, data, tracks, execution):
    truth = data["target_xy_px"]
    static = np.broadcast_to(data["query_xy_px"], truth.shape)
    forecasts = {"static": static, "frozen": tracks[meta["task"]]}
    if meta["task"] == "lift":
        forecasts["updated"] = tracks["probe"]
    for i, point in enumerate(truth):
        row = dict(task=meta["task"], execution=execution, tick=i, contact=int(data["contact"][i]),
                   target_x_px=point[0], target_y_px=point[1],
                   step_px=np.linalg.norm(point - truth[max(0, i-1)]))
        for name, path in forecasts.items():
            row[f"{name}_x_px"] = path[i, 0]
            row[f"{name}_y_px"] = path[i, 1]
            row[f"{name}_error_px"] = np.linalg.norm(path[i] - point)
        yield row


def rows(pilot, decoder):
    info = json.loads((pilot / "update-0001/metrics.json").read_text())
    if not (info["updated"] and info["revision"] == 1 and info["executions"] == 2
            and info["frozen_parameters_unchanged"] and info["exact_zero_adapter_replay"]):
        raise ValueError("Expected the verified single update")
    records, tracks = {}, {}
    for label, subdir in RECORDS.items():
        raw = pilot / "work" / subdir / "raw"
        meta = json.loads((raw / "metadata.json").read_text())
        if meta["task"] != ("lift" if label == "probe" else label):
            raise ValueError(f"Unexpected task for {label}")
        revision = info["adapter_identity"] if label == "probe" else "frozen"
        if meta["adapter_revision"] != revision:
            raise ValueError(f"Unexpected adapter revision for {label}")
        with np.load(raw / "arrays.npz", allow_pickle=False) as source:
            data = dict(source)
        records[label] = meta, data
        tracks[label] = validate(meta, data, json.loads((decoder / f"{label}.json").read_text()))
    if [records[k][0]["attempt_id"] for k in ("lift", "push")] != info["attempt_ids"]:
        raise ValueError("The two training records do not match the update")
    match(records["lift"], records["probe"])
    for label in ("lift", "probe", "push"):
        yield from errors(*records[label], tracks, "updated" if label == "probe" else "frozen")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("decoder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    results = list(rows(args.pilot, args.decoder))
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
