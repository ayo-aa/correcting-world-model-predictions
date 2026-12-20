from copy import deepcopy
import numpy as np
import pytest

import compare_forecasts as report


def sample():
    meta = dict(target_id="block", label_target_id="block", query_target_id="block",
                forecast_phase="pre", split="train", native_horizon=21, task="lift",
                image_hw=[101, 101], base_checkpoint="base", tracker_revision="tracker",
                sampling_seed=1, instruction="Lift", start_id="start", scene_revision="scene",
                sampler_settings={})
    data = {k: np.ones(1) for k in report.START}
    ticks = np.arange(21)
    points = np.column_stack([ticks, ticks])
    data.update(forecast_tick=ticks, pre_tick=ticks, executed_row=ticks, command_tick=ticks,
                post_tick=ticks + 1, executed_visible=np.ones(21, bool), target_xy_px=points,
                query_xy_px=points[0], target_xyz=np.column_stack([points, np.ones(21)]),
                world_to_pixel=np.eye(3, 4), contact=ticks >= 19)
    return meta, data, dict(exact_replay=True, tracks=points + 1, loss=0.00005)


def test_score_both_tracks_on_the_same_path():
    meta, data, decoder = sample()
    track = report.validate(meta, data, decoder)
    tracks = {"lift": track, "probe": track + 1, "push": track}
    rows = list(report.errors(meta, data, tracks, "frozen"))
    assert len(rows) == 21 and sum(r["contact"] for r in rows) == 2
    assert rows[-1]["frozen_error_px"] == pytest.approx(np.sqrt(2))
    assert rows[-1]["updated_error_px"] == pytest.approx(2 * np.sqrt(2))
    assert rows[-1]["static_error_px"] == pytest.approx(20 * np.sqrt(2))
    meta["task"] = "push"
    assert "updated_error_px" not in next(report.errors(meta, data, tracks, "frozen"))


@pytest.mark.parametrize("field", ["sampling_video_rng", "sampling_action_rng", "history_pose",
                                   "scene_state", "sampling_text_embedding"])
def test_require_matching_inputs(field):
    meta, data, _ = sample()
    other = deepcopy(data)
    other[field][0] += 1
    with pytest.raises(AssertionError):
        report.match((meta, data), (meta, other))


@pytest.mark.parametrize("change", ["label", "projection", "visibility", "loss", "phase", "replay"])
def test_reject_unmatched_supervision(change):
    meta, data, decoder = sample()
    if change == "label":
        meta["label_target_id"] = "other"
    if change == "projection":
        data["world_to_pixel"][0, 0] = 2
    if change == "visibility":
        data["executed_visible"][5] = False
    if change == "loss":
        decoder["tracks"] += 1
    if change == "phase":
        meta["forecast_phase"] = "post"
    if change == "replay":
        decoder["exact_replay"] = False
    with pytest.raises((AssertionError, ValueError)):
        report.validate(meta, data, decoder)
