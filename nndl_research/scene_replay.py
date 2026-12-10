"""Restore a collected decision and compare observed execution in a fresh simulator."""
import numpy as np

from .collection import PraxisTile, _plain, _shortfall
from .data import Record, load_record, validate_record
from .environments import OutcomeRules, TransferEnv


def _decode(value):
    if isinstance(value, dict):
        if value.keys() == {"float_sentinel"}:
            return float(value["float_sentinel"])
        return {key: _decode(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_decode(item) for item in value]
    return value


def _match(name, expected, actual, *, atol=0.0):
    expected, actual = np.asarray(expected), np.asarray(actual)
    equal = (np.allclose(expected, actual, atol=atol, rtol=0) if atol else np.array_equal(expected, actual))
    if expected.shape != actual.shape or not equal:
        raise ValueError(f"Scene replay mismatch in {name}")


def replay_saved_scene(directory):
    """Return a copy with verified scene status; sampler status remains as recorded."""
    record = load_record(directory)
    m, a = record.metadata, record.arrays
    if "tile_settings" not in m:
        raise ValueError("Scene replay requires the collector's saved tile settings")
    snapshot = _decode(m["scene_snapshot"])
    snapshot.update({k.removeprefix("scene_"): a[k] for k in m["scene_state_fields"]})
    tile = PraxisTile(*m["image_hw"], **m["tile_settings"])
    rules = dict(m["outcome_rules"])
    # Schema-one records without named predicates used the original terminal-lift and whole-settling rules.
    rules.setdefault("lift_primary", "terminal-height")
    rules.setdefault("drawer_rule", "full-settle-strict")
    env = TransferEnv(m["task"], seed=snapshot["seed"], fixture_variant=snapshot["fixture_variant"],
                      render=True, scene_scheme=snapshot.get("scene_scheme", "legacy"), rules=OutcomeRules(**rules))
    try:
        snapshot["status"] = type(env.blocks.status)(**snapshot["status"])
        env.restore(snapshot)
        obs = env.observe()
        transform = tile.transform(obs["exterior"].shape[:2])
        if env.prompt != m["instruction"] or obs["target_id"] != m["target_id"]:
            raise ValueError("Scene replay mismatch in instruction or target identity")
        for key, expected, actual in [
            ("raw exterior", a["history_raw_exterior"][-1], obs["exterior"]),
            ("exterior tile", a["history_exterior_rgb"][-1], tile.image(obs["exterior"])),
            ("wrist", a["history_wrist_rgb"][-1], obs["wrist"]),
            ("start pose", a["history_pose"][-1], np.asarray(obs["ee_pose"], dtype=np.float32)),
            ("start grip", a["history_grip"][-1], np.float32(obs["grip"])),
            ("start tick", a["history_tick"][-1], obs["tick"]),
            ("projection", a["world_to_pixel"], transform @ obs["projection"]),
        ]:
            _match(key, expected, actual)
        h, w = tile.hw
        if m.get("query_method") == "visible-preaction-center":
            _match("staged visibility", True, obs["executed_visible"])
            _match("pre-action query", a["query_xy_px"], (transform @ np.r_[obs["target_xy_px"], 1.])[:2])
        if "initial_target_xyz" in a:
            _match("initial target xyz", a["initial_target_xyz"], obs["target_xyz"], atol=1e-10)
        for row in a["executed_row"]:
            post = env.step(a["command_pose"][row], float(a["command_grip"][row]))
            for phase, frame in (("pre", obs), ("post", post)):
                _match(phase+" image", a[phase+"_rgb"][row], tile.image(frame["exterior"]))
                _match(phase+" tick", a[phase+"_tick"][row], frame["tick"])
            label = obs if m["forecast_phase"] == "pre" else post
            point = (transform @ np.r_[label["target_xy_px"], 1])[:2]
            visible = label["executed_visible"] and np.all((point >= 0) & (point < [w,h]))
            _match("target xyz", a["target_xyz"][row], label["target_xyz"], atol=1e-10)
            _match("target pixels", a["target_xy_px"][row], point if np.isfinite(point).all() else [0., 0.],
                   atol=1e-7)
            _match("visibility", a["executed_visible"][row], visible)
            _match("contact", a["contact"][row], label["contact"])
            obs = post
        if len(a["executed_row"]):
            if "final_native_target_xyz" in a:
                _match("final native target xyz", a["final_native_target_xyz"], obs["target_xyz"], atol=1e-10)
            if "continuation_rgb" in a:
                images, times = [], []
                def check_continuation(sample):
                    images.append(tile.image(sample["exterior"]))
                    times.append(sample["time_s"] - obs["time_s"])
                outcome = _plain(env.finish(continuation_observer=check_continuation))
                _match("continuation frames", a["continuation_rgb"], np.stack(images))
                _match("continuation times", a["continuation_time_s"], times, atol=1e-10)
            else:
                outcome = _plain(env.finish())
            if "physics_trace" in a:
                _match("substep outcome trace", a["physics_trace"], env.physics_trace, atol=1e-10)
            if "terminal_lift_3cm" not in m["outcome"] and "lift_primary" not in m["outcome_rules"]:
                outcome.pop("terminal_lift_3cm", None)
            if m["outcome"].keys() != outcome.keys():
                raise ValueError("Scene replay mismatch in outcome fields")
            for key, actual in outcome.items():
                if isinstance(actual, float):
                    _match(key, m["outcome"][key], actual, atol=1e-10)
                elif actual != m["outcome"][key]:
                    raise ValueError(f"Scene replay mismatch in {key}")
            _match("success", m["success"], outcome["success"])
            shortfall = outcome["task_shortfall_m"]
        else:
            shortfall = _shortfall(env, obs)
        _match("goal distance", m["goal_distance"], shortfall, atol=1e-10)
    finally:
        env.close()
    metadata = dict(m, scene_status="complete", scene_state_format="transfer-env-integration-v1")
    metadata.pop("scene_incomplete_reason", None)
    return validate_record(Record(metadata, a))
