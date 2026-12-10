"""Version-one paired records for a single native policy decision."""
from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np


@dataclass
class Record:
    metadata: dict
    arrays: dict


def require(value, message):
    if not value:
        raise ValueError(message)


def validate_record(record, *, require_replay=False):
    m, a = record.metadata, record.arrays
    require(type(m.get("schema_version")) is int and m["schema_version"] == 1,
            "Expected schema_version 1")
    for key in ("attempt_id", "start_id", "family_id", "instruction", "target_id", "query_target_id",
                "label_target_id", "landmark", "camera_id", "calibration_id", "base_checkpoint",
                "adapter_revision", "tracker_revision", "preprocessing_revision", "scene_revision",
                "visibility_rule", "termination_reason"):
        require(isinstance(m.get(key), str) and m[key].strip(), f"Missing {key}")
    require(m["target_id"] == m["query_target_id"] == m["label_target_id"], "Target identity mismatch")
    require(m.get("task") in ("lift", "push", "drawer"), "Unknown task")
    require(m.get("split") in ("train", "validation", "test"), "Unknown split")
    require(m.get("forecast_phase") in ("pre", "post"), "Specify pre or post forecast_phase")
    require(isinstance(m.get("sampler_settings"), dict) and m["sampler_settings"], "Missing sampler_settings")
    require(type(m.get("success")) is bool, "Specify boolean success")
    require(m["success"] or isinstance(m.get("failure_reason"), str) and m["failure_reason"].strip(),
            "Failed attempt needs failure_reason")
    for key in ("hz", "goal_distance"):
        require(type(m.get(key)) in (int, float) and np.isfinite(m[key]) and m[key] >= 0, f"Invalid {key}")
    require(m["hz"] > 0, "hz must be positive")
    for name, value in a.items():
        require(isinstance(value, np.ndarray) and value.dtype.kind in "biuf", f"Invalid dtype for {name}")
        require(np.isfinite(value).all(), f"Nonfinite {name}")

    def array(name, kinds, shape):
        value = a.get(name)
        require(value is not None and value.dtype.kind in kinds, f"Missing or invalid dtype for {name}")
        require(value.ndim == len(shape) and all(s is None or s == v for s, v in zip(shape, value.shape)),
                f"Invalid shape for {name}")
        return value

    video = array("forecast_rgb", "u", (None, None, None, 3))
    total, h, w, _ = video.shape
    require(type(m.get("native_horizon")) is int and m["native_horizon"] > 0, "Declare positive native_horizon")
    require(type(m.get("sampling_seed")) is int and m["sampling_seed"] >= 0, "Declare sampling_seed")
    require(isinstance(m.get("image_hw"), list) and all(type(x) is int for x in m["image_hw"])
            and m["image_hw"] == [h, w] and min(h, w) > 0, "Declared image_hw differs from saved tiles")
    require(m.get("generation_status") in ("generated", "failed"), "Declare generation_status")
    if m["generation_status"] == "failed":
        require(total == 0 and not m["success"], "Failed generation requires empty outputs and failure outcome")
    else:
        require(total == m["native_horizon"], "Generated row count differs from native_horizon")
    rows = array("executed_row", "iu", (None,))
    n = len(rows)
    require(n <= total and np.array_equal(rows, np.arange(n)), "Invalid executed prefix")
    array("command_pose", "f", (total, 12))
    array("command_grip", "f", (total,))
    pre = array("pre_rgb", "u", (n, h, w, 3))
    post = array("post_rgb", "u", pre.shape)
    history = array("history_exterior_rgb", "u", (None, h, w, 3))
    k = len(history)
    require(k > 0, "Missing observed history")
    wrist = array("history_wrist_rgb", "u", (k, None, None, 3))
    require(min(wrist.shape[1:3]) > 0, "Empty wrist images")
    require(all(x.dtype == np.uint8 for x in (video, pre, post, history, wrist)), "RGB requires uint8")
    array("history_pose", "f", (k, 7))
    array("history_grip", "f", (k,))
    ticks = array("history_tick", "iu", (k,))
    require(ticks[0] >= 0 and np.all(ticks[1:] >= ticks[:-1]), "Invalid history ticks")
    native = int(ticks[-1]) + np.arange(total)
    for name, expected in (("command_tick", native), ("pre_tick", native[:n]), ("post_tick", native[:n]+1),
                           ("forecast_tick", native + int(m["forecast_phase"] == "post"))):
        require(np.array_equal(array(name, "iu", expected.shape), expected), f"Incorrect {name}")
    require(not n or np.array_equal(history[-1], pre[0]), "History ends before the wrong start image")
    require(np.array_equal(post[:-1], pre[1:]), "Discontinuous execution images")
    query = array("query_xy_px", "f", (2,))
    require(0 <= query[0] < w and 0 <= query[1] < h, "Pre-action target query outside image")
    xyz = array("target_xyz", "f", (n, 3))
    xy = array("target_xy_px", "f", (n, 2))
    visible = array("executed_visible", "b", (n,))
    array("contact", "b", (n,))
    projection = array("world_to_pixel", "f", (3, 4))
    require(np.linalg.matrix_rank(projection) == 3, "Degenerate camera projection")
    pixels = np.column_stack((xyz, np.ones(n))) @ projection.T
    selected = pixels[visible]
    require(np.all(selected[:, 2] > 0), "Visible target behind camera")
    require(np.allclose(selected[:, :2] / selected[:, 2:], xy[visible], atol=1e-3, rtol=0),
            "Projection disagrees with visible target coordinates")
    require(np.all((xy[visible] >= 0) & (xy[visible] < [w, h])), "Visible target outside image")
    for kind in ("scene", "sampling"):
        status = m.get(f"{kind}_status")
        failed_inputs = kind == "sampling" and status == "failed_inputs_verified"
        if failed_inputs:
            require(m["generation_status"] == "failed" and
                    set(m.get("sampling_state_fields", [])) == {"sampling_video_rng", "sampling_action_rng"}
                    and m.get("sampling_verification"), "Invalid failed-generation sampling evidence")
        require(failed_inputs or status in ("complete", "incomplete"), f"Missing {kind}_status")
        if status == "complete" or failed_inputs:
            fields = m.get(f"{kind}_state_fields")
            require(isinstance(fields, list) and fields and
                    all(isinstance(key, str) and key.startswith(kind + "_") and
                        key in a and a[key].size for key in fields), f"Missing {kind} state arrays")
            require(isinstance(m.get(f"{kind}_state_format"), str) and m[f"{kind}_state_format"].strip(),
                    f"Missing {kind} state format")
        else:
            reason = m.get(f"{kind}_incomplete_reason")
            require(isinstance(reason, str) and reason.strip(), f"Specify missing {kind} state")
            require(not require_replay, f"Incomplete {kind} state: {reason}")
    return record


def failed_generation_record(metadata, starting_arrays, *, reason):
    """Preserve an allocated start when the policy fails to produce a valid native pair."""
    require(isinstance(reason, str) and reason.strip(), "Supply the policy failure reason")
    m = dict(metadata, generation_status="failed", termination_reason="generation_failure",
             success=False, failure_reason=reason)
    h, w = m["image_hw"]
    empty = {
        "forecast_rgb": ((0, h, w, 3), np.uint8), "command_pose": ((0, 12), float),
        "command_grip": ((0,), float), "pre_rgb": ((0, h, w, 3), np.uint8),
        "post_rgb": ((0, h, w, 3), np.uint8), "target_xyz": ((0, 3), float),
        "target_xy_px": ((0, 2), float), "contact": ((0,), bool), "executed_visible": ((0,), bool),
    }
    for name in ("executed_row", "command_tick", "forecast_tick", "pre_tick", "post_tick"):
        empty[name] = ((0,), np.int64)
    require(starting_arrays.keys().isdisjoint(empty), "Supply only starting context to the failure recorder")
    arrays = {**starting_arrays, **{key: np.empty(shape, dtype=dtype) for key, (shape, dtype) in empty.items()}}
    return validate_record(Record(m, arrays))


def load_record(directory, *, require_replay=False):
    path = Path(directory)
    if not (path / "metadata.json").exists() and (path / "summary.json").exists():
        raise ValueError("Legacy episode recording lacks versioned scene/sampling state, observed history, "
                         "target projection and visibility. Collect a new paired decision.")
    metadata = json.loads((path / "metadata.json").read_text())
    with np.load(path / "arrays.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    return validate_record(Record(metadata, arrays), require_replay=require_replay)


def save_record(directory, record):
    validate_record(record)
    path = Path(directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    with TemporaryDirectory(dir=path.parent) as temp:
        bundle = Path(temp) / "record"
        bundle.mkdir()
        (bundle / "metadata.json").write_text(json.dumps(record.metadata, allow_nan=False, indent=2) + "\n")
        np.savez_compressed(bundle / "arrays.npz", **record.arrays)
        bundle.rename(path)
