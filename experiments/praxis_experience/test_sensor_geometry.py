"""Check calibration against MuJoCo and try missing, noisy and parallel rays."""
import numpy as np
import pytest

from image_tracks import project
from sensor_geometry import (position, pixels, sightlines, cameras, fingers, tracked_motion,
                             CENTER, FOCAL_LENGTH)
from test_continuation_learning import mock_panel
from test_partial_execution import setup


def test_cameras_reproduce_both_model_views():
    from praxis_sim.env import SimEnv
    from praxis_sim.scripted import ScriptedPick
    from praxis_sim.pose import wire_to_arrays
    with SimEnv(setup("peg_in_hole_6mm")) as env:
        obs = env.reset(2001)
        policy = ScriptedPick()
        policy.reset(env)
        for k in range(4):
            for u in np.column_stack(wire_to_arrays(policy.step(obs))):
                obs = env.step(u[:12], float(u[12]))
                hand = np.r_[obs.ee_pose.astype(float), obs.grip]
                eye, axes = cameras(hand)
                for j, camera in enumerate(["exterior", "wrist"]):
                    slot = env.model.camera(camera).id
                    np.testing.assert_allclose(eye[j], env.data.cam_xpos[slot], atol=1.e-6, rtol=0.)
                    np.testing.assert_allclose(axes[j], env.data.cam_xmat[slot].reshape(3, 3), atol=1.e-6, rtol=0.)
                np.testing.assert_allclose(fingers(hand), env.arm.pinch(), atol=1.e-6, rtol=0.)


def test_recover_known_3d_motion():
    h = mock_panel(5)["hand"][:, :2].copy()
    h[..., 2] = .30
    p = fingers(h)
    p[:, 1, :] += [.01, -.005, -.025]
    track = np.zeros((5, 2, 2, 8))
    track[..., 0] = 1.
    track[..., 1:3] = pixels(h, p)
    np.testing.assert_allclose(track[..., 0, 1:3], project(p))
    x = position(h, track)
    np.testing.assert_allclose(x["point"], p, atol=1.e-9)
    assert x["valid"].all()
    y, keep = tracked_motion(h, track)
    np.testing.assert_allclose(y, np.diff(p, axis=1)[:, 0]*1000., atol=1.e-8)
    assert keep.all()
    track[0, 0, 1, 0] = 0.
    z, ok = tracked_motion(h, track)
    assert not ok[0] and ok[1:].all()
    np.testing.assert_array_equal(z[0], 0.)


def test_degeneracy_and_invalid_measurement():
    h = mock_panel(4)["hand"][:, 0].copy()
    h[:, 2] = .35
    o, axes = cameras(h)
    t = np.zeros((4, 2, 8))
    t[..., 0] = 1.
    d = np.broadcast_to([.5, 0., -1.], (4, 2, 3))
    local = np.einsum("...ij,...i->...j", axes, d)
    t[..., 1:3] = CENTER-local[..., :2]*[1., -1.]*FOCAL_LENGTH[:, None]/local[..., 2:]
    assert not position(h, t)["valid"].any()
    with pytest.raises(ValueError):
        pixels(h, h[:, :3]+[0., 0., 1.])
    t[0, 0, 1] = np.nan
    with pytest.raises(ValueError):
        sightlines(h, t)
