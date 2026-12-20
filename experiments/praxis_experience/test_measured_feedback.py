"""Check the observation boundary, stereo measurements and response targets."""
import os
from pathlib import Path

import numpy as np
import pytest

import measured_feedback as feedback
import motion_baseline as physics
import motion_evaluation as evaluation
import motion_learner as learner
import recorded_motion as recorded
import sensor_pairs as views
from sensor_geometry import fingers, pixels
from test_continuation_learning import mock_panel


def setup(n=6):
    x = recorded.preparation(mock_panel(n))
    x["hand"][:, 2] = .28
    x["hand"][:, 7] = .4
    tip = fingers(x["hand"])
    track = np.zeros_like(x["now"])
    track[:, :, 0] = 1.
    track[:, :, 1:3] = pixels(x["hand"], tip)
    x["now"] = track
    x["request"].fill(0.)
    x["request"][..., 0] = np.linspace(2., 24., 12)
    x["finger"][:, :13, :] = .8
    return x


def test_nonprivileged_color_choice_and_missing_images():
    x = setup()
    n = len(x["hand"])
    table = np.zeros((n, 2, 3, 8))
    table[:, :, 2] = x["now"]
    table[:, 0, 0] = x["now"][:, 0]
    table[0] = 0.
    table[1, 1, 2] = 0.
    ix = views.select(x["hand"], x["request"], table, "spatial")
    np.testing.assert_array_equal(ix, [-1, 0, 2, 2, 2, 2])
    screen = views.select(x["hand"], x["request"], table, "screen")
    np.testing.assert_array_equal(screen, [-1, 0, 0, 0, 0, 0])
    assert not views.pick(table, ix)[0].any()
    np.testing.assert_array_equal(views.pick(table, ix)[2:], x["now"][2:])
    forecast = np.repeat(table[:, None], 2, axis=1)
    a, j = views.visible(dict(x, body="irrelevant"), table, forecast, "spatial")
    assert set(a) == set(recorded.OBSERVED)
    np.testing.assert_array_equal(j, ix)
    forecast += 500.
    b, k = views.visible(x, table, forecast, "spatial")
    np.testing.assert_array_equal(k, ix)
    np.testing.assert_array_equal(a["now"], b["now"])
    with pytest.raises(ValueError):
        views.pick(table, ix+2)


def test_fall_prior_contact_separation_and_missingness():
    p = setup()
    u = p["request"][:, 0, -1]
    result = physics.rule(p)
    np.testing.assert_allclose(result["fall"][:, 0], u)
    np.testing.assert_allclose(result["contact"][:, 13], 0.)
    np.testing.assert_allclose(result["fall"][:, 13, :2], 0.)
    np.testing.assert_allclose(result["fall"][:, 13, 2], physics.LEVEL-1000.*fingers(p["hand"])[:, 2])
    p["hand"][0, 7] = 0.
    p["hand"][1, 7] = 1.
    p["now"][2, 1, 0] = 0.
    z = physics.rule(p)
    np.testing.assert_array_equal(z["fall"][:3, 13], 0.)
    np.testing.assert_array_equal(z["fall"][2], z["gate"][2])
    with pytest.raises(ValueError):
        physics.rule(dict(p, success=np.ones(6)))


def test_gain_residual_and_video_boundary():
    p = setup()
    features = learner.encode(p)
    rows = np.arange(len(p["hand"]))
    actions = np.array([0, 1, 9, 14, 17, 24])
    x = features.take(rows, actions)
    y = p["request"][rows, actions, -1]-np.arange(len(rows))[:, None]
    for kind in learner.TARGETS:
        a = learner.restore(x, learner.target(x, y, kind), kind)
        np.testing.assert_allclose(a, y)
        pred = learner.run(x, features, y, np.ones(len(y)), 591, kind, trees=3)
        assert pred.shape == (len(rows), 25, 3) and np.isfinite(pred).all()
    z = learner.encode(dict(p, forecast=p["forecast"]+1.))
    np.testing.assert_array_equal(features.select("geometry"), z.select("geometry"))
    assert not np.array_equal(features.select("video"), z.select("video"))
    with pytest.raises(ValueError):
        learner.fit(x, y, np.ones(len(y)), 591, "residual", "hand", 3)
    with pytest.raises(ValueError):
        learner.encode(dict(p, displacement=y))


def test_measured_feedback_rejects_missing_rays():
    p = setup()
    n = len(p["hand"])
    h = np.repeat(p["hand"][:, None], 26, axis=1)
    points = fingers(h)
    points[:, 1:, 0] += np.arange(25)*.001
    images = np.zeros((n, 26, 2, 3, 8))
    images[:, :, :, 1, 0] = 1.
    images[:, :, :, 1, 1:3] = pixels(h, points)
    images[0, 0, 1, 1] = 0.
    images[1, 4, 0, 1] = 0.
    selected = np.ones(n, int)
    info = feedback.track(p, selected, h, images)
    assert not info["ok"][0].any() and info["ok"][1].sum() == 24
    assert not info["ok"][1, 3] and info["ok"][2:].all()
    np.testing.assert_allclose(info["start"], 0., atol=1.e-10)
    np.testing.assert_allclose(info["motion"][2, :, 0], np.arange(25), atol=1.e-8)
    np.testing.assert_allclose(info["motion"][:, :, 1:], 0., atol=1.e-8)
    h[0, 0, 0] += .0001
    with pytest.raises(AssertionError):
        feedback.track(p, selected, h, images)


def test_early_and_late_recorded_measurements():
    root = Path(os.environ.get("PRAXIS_RECORDINGS", "."))
    name = "stack_three_blocks-2000.npz"
    if not (root/"colors"/name).exists() or not (root/"tapes"/name).exists():
        pytest.skip("This check uses the original frames")
    rows = list(recorded.windows(root/"tapes"/name, root/"colors"/name))
    p = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    v, _, y, ok = evaluation.early_inputs(p, "screen")
    y2, valid = recorded.chronicle(p)
    np.testing.assert_array_equal(y, y2)
    np.testing.assert_array_equal(ok, valid)
    assert set(v) == set(recorded.OBSERVED)
    p["truth"].fill(np.nan)
    p["initial"].fill(np.nan)
    p["all_after"].fill(0.)
    w, _, _, good = evaluation.early_inputs(p, "spatial")
    assert not good.any()
    p["after"].fill(0.)
    u, _, _, _ = evaluation.early_inputs(p, "screen")
    for k in v:
        np.testing.assert_array_equal(v[k], u[k])
    assert np.isfinite(learner.encode(w).select("video")).all()
