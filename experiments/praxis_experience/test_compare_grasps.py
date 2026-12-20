import numpy as np
import pytest

from compare_grasps import heights


def sample():
    columns = ["time_s", "target_x_m", "target_y_m", "target_z_m", "purple_block_z_m", "red_cube_z_m"]
    meta = dict(task="lift", target_id="purple_block", hz=15, native_horizon=21,
                forecast_phase="pre", native_start_time_s=0, native_end_time_s=1.4,
                praxis_lift_threshold_m=.05, praxis_lift_hold_ticks=4,
                outcome_rules={"lift_primary": "praxis-pick-color-block", "raise_distance": .1},
                block_rest_height_m={"purple": .02, "red": .02}, physics_trace_columns=columns,
                success=True, outcome={"lift_m": .1, "stock_lift": True})
    trace = np.zeros((36, len(columns)))
    trace[:, 0] = np.arange(1, 37) / 15
    trace[:, 3:] = .02
    trace[18:21, 3:5] += .06
    trace[26:, 3:5] += .1
    target = np.vstack([trace[0, 1:4], trace[:20, 1:4]])
    return meta, dict(physics_trace=trace, target_xyz=target, final_native_target_xyz=trace[20, 1:4].copy())


def test_brief_native_lift_then_scripted_success():
    records = list(heights(*sample(), "frozen"))
    assert len(records) == 36
    assert records[20]["controller"] == "praxis" and records[20]["success"] == 0
    assert records[21]["controller"] == "script"
    assert next(r["tick"] for r in records if r["success"]) == 30


def test_native_hold_counts_before_the_script():
    meta, data = sample()
    data["physics_trace"][17, 3:5] += .06
    data["target_xyz"][18, 2] += .06
    records = list(heights(meta, data, "updated"))
    assert next(r["tick"] for r in records if r["success"]) == 21


@pytest.mark.parametrize("case", ["clock", "distractor", "boundary", "outcome", "truncated"])
def test_validate_trace_and_result(case):
    meta, data = sample()
    if case == "clock":
        meta["native_end_time_s"] += 1 / 15
    if case == "distractor":
        data["physics_trace"][12, 5] += .08
    if case == "boundary":
        data["final_native_target_xyz"][2] += .01
    if case == "outcome":
        meta["success"] = False
    if case == "truncated":
        data["physics_trace"] = data["physics_trace"][:-1]
    with pytest.raises((ValueError, AssertionError)):
        list(heights(meta, data, "frozen"))
