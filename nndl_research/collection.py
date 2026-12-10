"""Collect one staged, first-call paired decision from a rendered transfer environment."""
from dataclasses import asdict, dataclass, field, is_dataclass
import numpy as np

from .data import Record, failed_generation_record, validate_record


class PolicyFailure(Exception):
    """A policy failed to produce a usable native pair before execution."""


@dataclass
class NativePair:
    canvas: np.ndarray
    pose: np.ndarray
    grip: np.ndarray
    seed: int
    replay_arrays: dict = field(default_factory=dict)
    replay_dtypes: dict = field(default_factory=dict)


class PraxisTile:
    """Apply the pinned tile preprocessing and its pixel-center projection transform."""

    def __init__(self, height, width, tolerance, antialias):
        self.hw = (height, width)
        self.tolerance = tolerance
        self.antialias = antialias

    def image(self, frame):
        from praxis.single_arm import _tile_view
        return _tile_view(frame, *self.hw, self.tolerance, self.antialias)[0].permute(1, 2, 0).numpy()

    def transform(self, raw_hw):
        from praxis.robot_io import aspect_crop_box
        from praxis.single_arm import NATIVE_VIEW, fit_resize_size
        h, w = self.hw
        crop_hw = NATIVE_VIEW if self.antialias else self.hw
        y0, y1, x0, x1 = aspect_crop_box(*raw_hw, *crop_hw, self.tolerance)
        rh, rw = fit_resize_size(w) if self.antialias else self.hw
        if rh < h or rw < w:
            raise ValueError("Fit resize is smaller than the requested tile")
        sy, sx = rh / (y1 - y0), rw / (x1 - x0)
        dy = (0.5 - y0) * sy - 0.5 - (rh - h) // 2
        dx = (0.5 - x0) * sx - 0.5 - (rw - w) // 2
        return np.array([[sx, 0, dx], [0, sy, dy], [0, 0, 1.]])


def _plain(value):
    if is_dataclass(value):
        return _plain(asdict(value))
    if isinstance(value, dict):
        return {key: _plain(v) for key, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return {"float_sentinel": str(value)}
    return value


def _shortfall(env, obs):
    if env.task == "drawer":
        return max(0., env.rules.drawer_extension - obs["extension_m"])
    if env.task == "push":
        return max(0., float(np.linalg.norm(obs["target_xyz"][:2] - env.goal)) - env.rules.goal_radius)
    height = env.blocks.cfg.lift_height if env.rules.lift_primary == "praxis-pick-color-block" else env.rules.lift_height
    return max(0., height - float(obs["target_xyz"][2] - env.start[2]))


def collect_decision(env, generate, tile, metadata, *, query_xy_px, sampling_arrays=None):
    """Use one observed start frame and execute exactly one full valid native pair."""
    start = env.observe()
    if start.get("executed_visible") is None:
        raise ValueError("Paired collection requires rendered observations and visibility")
    snap = env.snapshot()
    transform = tile.transform(start["exterior"].shape[:2])
    p = transform @ start["projection"]
    h, w = tile.hw
    context = {
        "history_exterior_rgb": tile.image(start["exterior"])[None],
        "history_raw_exterior": start["exterior"][None].copy(),
        "history_wrist_rgb": start["wrist"][None].copy(),
        "history_pose": np.asarray(start["ee_pose"], dtype=np.float32)[None],
        "history_grip": np.asarray([start["grip"]], dtype=np.float32),
        "history_tick": np.array([start["tick"]]), "world_to_pixel": p,
        "query_xy_px": np.asarray(query_xy_px, dtype=float),
    }
    if sampling_arrays:
        if any(not key.startswith("sampling_") for key in sampling_arrays):
            raise ValueError("Sampler state fields require the sampling_ prefix")
        context.update(sampling_arrays)
    snap_fields = {key: _plain(value) for key, value in snap.items() if not isinstance(value, np.ndarray)}
    state_keys = []
    for key, value in snap.items():
        if isinstance(value, np.ndarray):
            name = "scene_" + key
            state_keys.append(name)
            context[name] = value.copy()
    m = dict(metadata, schema_version=1, task=env.task, instruction=env.prompt,
             target_id=env.target_id, label_target_id=env.target_id, query_target_id=env.target_id,
             landmark="drawer-front center" if env.task == "drawer" else "designated block center",
             image_hw=[h, w], camera_id="exterior", calibration_id="fixed exterior with native tile transform",
             visibility_rule="raw landmark rounded to target segmentation geometry and inside reporting tile",
             scene_snapshot=snap_fields, scene_state_fields=state_keys, outcome_rules=_plain(env.rules),
             tile_settings={"tolerance": tile.tolerance, "antialias": tile.antialias},
             scene_status="incomplete", scene_incomplete_reason="Bundle restoration awaits a loader-level replay check",
             sampling_status="incomplete", sampling_state_fields=list(sampling_arrays or {}),
             sampling_incomplete_reason="Native regeneration and all active random sources await verification",
             hz=15, goal_distance=float(_shortfall(env, start)), goal_distance_unit="task shortfall in metres")
    history = {"image.exterior": context["history_raw_exterior"], "image.wrist": context["history_wrist_rgb"],
               "robot_state.ee_pose": context["history_pose"], "grip": context["history_grip"][:, None],
               "descriptor": "praxis.sim"}
    try:
        pair = generate(history)
        total = m["native_horizon"]
        if pair.seed != m["sampling_seed"]:
            raise ValueError("Native sampler seed differs from allocated seed")
        if (pair.canvas.shape != (total, h, 2*w, 3) or pair.canvas.dtype != np.uint8
                or pair.pose.shape != (total, 12) or pair.grip.shape != (total,)):
            raise PolicyFailure("Invalid native forecast or command dimensions")
        for key, value in (("pose", pair.pose), ("grip", pair.grip)):
            bad = np.argwhere(~np.isfinite(value))
            if bad.size:
                raise PolicyFailure(f"Nonfinite command {key} at row {bad[0, 0]}")
    except (PolicyFailure, TimeoutError) as error:
        return failed_generation_record(m, context, reason=f"{type(error).__name__}: {error}")

    pre, post, xyz, points, visible, contact, pre_tick, post_tick = [], [], [], [], [], [], [], []
    observed = start
    for pose, grip in zip(pair.pose, pair.grip, strict=True):
        following = env.step(pose, float(grip))
        pre.append(tile.image(observed["exterior"]))
        post.append(tile.image(following["exterior"]))
        pre_tick.append(observed["tick"])
        post_tick.append(following["tick"])
        label = observed if m["forecast_phase"] == "pre" else following
        if label["target_id"] != env.target_id or not np.allclose(transform @ label["projection"], p):
            raise ValueError("Camera calibration or target changed during the chunk")
        point = (transform @ np.r_[label["target_xy_px"], 1.])[:2]
        in_tile = np.all(np.isfinite(point)) and np.all((point >= 0) & (point < [w, h]))
        xyz.append(label["target_xyz"])
        points.append(point if np.all(np.isfinite(point)) else [0., 0.])
        visible.append(bool(label["executed_visible"] and in_tile))
        contact.append(label["contact"])
        observed = following
    continuation = []
    elapsed = []
    if m.get("split") == "test":
        def observe_continuation(obs):
            continuation.append(tile.image(obs["exterior"]))
            elapsed.append(obs["time_s"] - observed["time_s"])
        outcome = _plain(env.finish(continuation_observer=observe_continuation))
    else:
        outcome = _plain(env.finish())
    m.update(generation_status="generated", success=outcome["success"], outcome=outcome,
             goal_distance=float(outcome["task_shortfall_m"]), termination_reason="native_chunk_complete",
             failure_reason="" if outcome["success"] else "task completion predicate failed")
    arrays = dict(context, forecast_rgb=pair.canvas[:, :, :w], forecast_wrist_rgb=pair.canvas[:, :, w:],
                  command_pose=pair.pose, command_grip=pair.grip, executed_row=np.arange(total),
                  command_tick=np.asarray(pre_tick), pre_tick=np.asarray(pre_tick), post_tick=np.asarray(post_tick),
                  forecast_tick=np.asarray(pre_tick if m["forecast_phase"] == "pre" else post_tick),
                  pre_rgb=np.stack(pre), post_rgb=np.stack(post), target_xyz=np.stack(xyz),
                  target_xy_px=np.stack(points), executed_visible=np.asarray(visible), contact=np.asarray(contact))
    arrays.update(initial_target_xyz=start["target_xyz"].copy(), final_native_target_xyz=observed["target_xyz"].copy())
    if hasattr(env, "physics_trace"):
        m["block_rest_height_m"] = dict(env.blocks.rest)
        m["lift_control_frequency_hz"] = 15
        m["praxis_lift_threshold_m"] = env.blocks.cfg.lift_height
        m["praxis_lift_hold_ticks"] = env.blocks.hold_ticks
        m["physics_trace_columns"] = ["time_s", "target_x_m", "target_y_m", "target_z_m", "extension_m",
            "robot_target_contact", "fixture_contact",
            *[env.model.geom(i).name + "_" + axis + "_m" for i in sorted(env.block_geoms) for axis in "xyz"]]
        m["native_end_time_s"] = observed["time_s"]
        m["native_start_time_s"] = start["time_s"]
        arrays["physics_trace"] = np.asarray(env.physics_trace)
    if continuation:
        arrays.update(continuation_rgb=np.stack(continuation), continuation_time_s=np.asarray(elapsed))
    arrays.update(pair.replay_arrays)
    m["replay_dtypes"] = pair.replay_dtypes
    return validate_record(Record(m, arrays))
