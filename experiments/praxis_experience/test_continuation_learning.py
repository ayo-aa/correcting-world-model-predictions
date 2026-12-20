"""Protect the information boundary, paired contrasts and training design."""
import os
from pathlib import Path

import numpy as np
import pytest

import continuation_data as data
import continuation_learning as model
import continuation_score as score
from response_data import stack, subset
from response_memory import distances_to_goal, objectives


def mock_panel(n=12):
    rng = np.random.default_rng(127)
    test = []
    for i in range(n):
        hand = np.zeros((10, 8))
        hand[:, 0] = .44
        hand[:, 2] = .09
        hand[:, 4] = 1.
        hand[:, 7] = rng.uniform(.01, .6)
        cmd = np.zeros((21, 13))
        cmd[:, 0] = .45+rng.uniform(-.01, .01)
        cmd[:, 2] = .09
        cmd[:, 3:12] = np.diag([1., -1., -1.]).reshape(-1)
        cmd[:, 12] = np.linspace(.25, .95, 21)
        seen = np.zeros((3, 2, 3, 8))
        seen[:, :, 0, :4] = [1., 200., 108., 201.]
        pred = seen.copy()
        pred[:, :, 0, 1] = 193.+i
        record, color = data.features(hand, cmd, seen, pred)
        assert color == "red"
        test.append(record)
    p = {k: np.stack([r[k] for r in test]) for k in test[0]}
    return p


def test_inverse_and_query_input_set():
    p = mock_panel()
    with pytest.raises(ValueError):
        model.blocks(dict(**p, contact=np.ones(12)))
    z = model.blocks(p)
    x = model.encode(z, "error")
    raw = model.encode(z, "raw")
    assert raw.shape == x.shape
    obs = model.channels(np.concatenate([p["past"], p["now"][:, None]], axis=1))
    np.testing.assert_allclose(model.flat(obs[:, 1:])-z["error"], z["raw"])
    v = dict(p, dream=8*p["dream"])
    np.testing.assert_array_equal(model.encode(model.blocks(v), "history"), model.encode(z, "history"))
    for k in ("past", "dream", "motion"):
        v = dict(p, **{k: p[k]*0.})
        np.testing.assert_array_equal(model.encode(model.blocks(v), "now"), model.encode(z, "now"))
    with pytest.raises(ValueError):
        data.features(p["hand"][0, 1:], p["cmd"][0], np.zeros((3, 2, 3, 8)), np.zeros((3, 2, 3, 8)))


def test_gain_and_offset_reconstruct_even_for_no_motion():
    rng = np.random.default_rng(211)
    x, y = rng.normal(size=(2, 30, 25, 3))
    x[:3] = 0.
    z = model.response(y, x)
    assert (z[..., 0] >= 0.).all() and (z[..., 0] <= model.WEIGHT).all()
    np.testing.assert_allclose(model.decode(z, x), y)
    assert np.isfinite(z).all()


def test_native_label_access_and_random_count():
    p = mock_panel()
    x = model.encode(model.blocks(p), "history")
    ids, j = model.rows_for(12, "one", 9)
    np.testing.assert_array_equal(ids, np.arange(12))
    assert (j > 0).all() and (j < 25).all()
    y = p["request"][:, :, -1].copy()
    net = model.fit_pooled(p, x, y, np.ones(12), "one", 9, ntrees=4)
    a = model.predict_pooled(net, p, x, True)
    y2 = y.copy()
    y2.fill(np.nan)
    y2[ids, j] = y[ids, j]
    net2 = model.fit_pooled(p, x, y2, np.ones(12), "one", 9, ntrees=4)
    np.testing.assert_array_equal(model.predict_pooled(net2, p, x, True), a)
    with pytest.raises(ValueError):
        model.fit_pooled(p, x, y, np.ones(12), "native", 9, ntrees=4)
    native = model.fit_pooled(p, x, y[:, 0], np.ones(12), "native", 9, ntrees=4)
    assert model.predict_pooled(native, p, x, True).shape == (12, 25, 3)


def test_exact_and_constant_errors():
    p = mock_panel()
    truth = p["request"][:, :, -1]
    goal = objectives(p)
    pref = distances_to_goal(truth[:, None], goal)[:, 0]
    failure = np.zeros((12, 25), bool)
    s, choice = score.measure(truth, truth, pref, goal, failure)
    for name in ("effect", "original", "selected", "decision", "failure"):
        np.testing.assert_allclose(s[:, score.METRICS.index(name)], 0.)
    assert choice.shape == (12, 7)
    np.testing.assert_allclose(s[:, score.METRICS.index("opportunity")], s[:, score.METRICS.index("improvement")])
    r, _ = score.measure(truth, truth+5., pref, goal, failure)
    np.testing.assert_allclose(r[:, score.METRICS.index("effect")], 0., atol=1.e-8)
    np.testing.assert_allclose(r[:, score.METRICS.index("position")], np.sqrt(75.))


def test_end_to_end_without_physics(tmp_path):
    p = mock_panel()
    p.update(task=np.repeat(["peg", "stack"], 6), scene=np.tile([1, 1, 2, 2, 3, 3], 2),
             split=np.repeat("train", 12), call=np.tile([0, 1], 6), cell=np.zeros(12, int),
             nominal=p["request"][:, 0, -1], flags=np.zeros((12, 25, 4), bool))
    for k in ("body", "target", "tracked", "job", "color"):
        p[k] = np.repeat("example", 12)
    for k in ("terminal", "displacement", "instructed"):
        p[k] = p["request"][:, :, -1].copy()
    q = dict(p, split=np.repeat("eval", 12), scene=p["scene"]+5)
    a = score.evaluate(p, q, tmp_path/"test", seeds=(93,), trees=3)
    assert a["effect"]["follow"]["mean"] == 0.
    with pytest.raises(AssertionError):
        score.evaluate(p, p, tmp_path/"leak", seeds=(93,), trees=3)


def test_source_archives():
    r = Path(os.environ.get("PRAXIS_RECORDINGS", "."))
    f = "stack_three_blocks-2000.npz"
    if not all((r/d/f).exists() for d in ("tapes", "colors")):
        pytest.skip("The native records are optional test fixtures")
    p = stack(v[0] for v in data.from_tape(r/"tapes"/f, r/"colors"/f))
    a = np.load(r/"tapes"/f, allow_pickle=False)
    np.testing.assert_array_equal(p["hand"][0, :, :7], a["hand"][:10])
    np.testing.assert_array_equal(p["cmd"][0, :, :12], a["pose"][:21])
    assert set(data.visible(p)) == set(data.INPUTS) and p["dream"].shape[1] == 3
