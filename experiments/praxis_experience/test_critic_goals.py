from types import SimpleNamespace as NS
import numpy as np
import pytest
import critic_goals as cg


def sample(monkeypatch, name="lift_cube", n=1, **options):
    half = np.tile([.025, .025, .025], (5, 1))
    monkeypatch.setattr(cg, "names_for", lambda env: list(range(n)))
    env = NS(model=NS(geom=lambda i: NS(size=half[i])), task=NS(
        cfg=NS(table_top_z=.2, lift_height=.05), name=name, **options))
    xyz = np.array([[.4,.2,.24],[.55,.27,.225],[.6,.3,.225],[0.,0.,0.],[0.,0.,0.]])
    return env, xyz, half, np.arange(5) < n


def test_lift_measures_remaining_height(monkeypatch):
    a = sample(monkeypatch)
    g = cg.encode(*a)
    np.testing.assert_allclose(g[0], [1.,0.,0.,.035,0.,0.,0.,0.], atol=1.e-6)
    assert not g[1:].any()


def test_displacement_and_tolerance(monkeypatch):
    a = sample(monkeypatch, "cube_in_tray", inside=.08,
               place_target=lambda: np.array([.5,.1,.225]))
    g = cg.encode(*a)
    np.testing.assert_allclose(g[0], [1.,.1,-.1,-.015,.02,.006,1.,1.], atol=1.e-6)
    with pytest.raises(AssertionError):
        cg.encode(*a[:-1], np.ones(5))


def test_choose_local_support(monkeypatch):
    a = sample(monkeypatch, "stack_three_blocks", n=3)
    monkeypatch.setattr(cg, "extract", lambda *_: NS(base=-1, active=(0,1,2), half=[.025]*3))
    g = cg.encode(*a)
    np.testing.assert_allclose(g[1], [1.,.05,.03,.05,.025,.012,1.,1.], atol=1.e-6)
    assert g[:,0].sum() == 3


def test_bowl_exit_uses_outward_distance(monkeypatch):
    a = sample(monkeypatch, "block_out_of_bowl", out_distance=.13)
    monkeypatch.setattr(cg, "extract", lambda *_: NS(active=(0,), half=[.025], bowl=(.41,.21)))
    np.testing.assert_allclose(cg.encode(*a)[0], [1.,.01,.01,-.015,.13,.01,-1.,1.], atol=1.e-6)
