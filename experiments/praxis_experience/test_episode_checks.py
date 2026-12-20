"""Make sure our analysis preserves the pairing in trajectories and sensor histories."""
import os
from pathlib import Path

import numpy as np
import pytest

from bend_components import split, summarize
from bend_plan import CONDITIONS
import spectrum_score as s
import error_score as error


def test_translation_and_residual_energy():
    d = np.linspace(-1., 1., 24)
    z = np.column_stack((3.*d, np.zeros(24), 2.*d))
    const = np.broadcast_to([2., 3., -4.], z.shape)
    assert split(z, z)["average_fraction"] == pytest.approx(0.)
    assert split(const, z)["average_fraction"] == pytest.approx(1.)
    v = split(z+const, z)
    assert v["combined"] == pytest.approx(v["level"]+v["shape"])
    assert v["level"] == pytest.approx(-29.)
    assert v["shape"] == pytest.approx((z**2).sum(1).mean())
    assert split(z+const, z+const)["shape_slope"] == pytest.approx(1.)
    assert split(z, z)["velocity_slope"] == pytest.approx(1.)
    with pytest.raises(ValueError):
        split(z[:-1], z[:-1])


def test_pairwise_movement_matching_keeps_the_layout():
    a, b = CONDITIONS
    samples = {"peg-2200": {a: dict(rms=10.), b: dict(rms=12.)},
               "stack-2200": {a: dict(rms=10.), b: dict(rms=13.)},
               "stack-2201": {a: dict(rms=6.), b: dict(rms=7.)}}
    assert summarize(samples, 1.01) is None
    m = summarize(samples, 1.25)
    assert m["n"] == m["scenes"] == 2
    np.testing.assert_allclose(m["stats"]["rms"]["gap"], [1.5, 1., 2.])
    all_cases = summarize(samples)
    assert all_cases["n"] == 3 and all_cases["scenes"] == 2


def test_one_attempt_and_paired_observations_without_privileged_outcomes():
    folder = Path(os.environ.get("PRAXIS_RECORDINGS", "."))
    if not (folder/"feedback/spectrum/n16/experiments.npz").is_file():
        pytest.skip("This test requires the archived 16-episode assignments")
    b, camera = s.training(folder, 16)
    with np.load(folder/"feedback/spectrum/n16/experiments.npz", allow_pickle=False) as f:
        plans = {k: f[k] for k in s.planner.STRATEGIES}
        np.testing.assert_array_equal(b["call"], f["call"])
    _, _, q = s.data(folder, "source")
    small = s.gentle_data.dataset(folder, "source", q)
    query = error.library.Query.build(error.evaluation.visible(small, "spatial"),
                                      error.targets(error.preparation(small))["original"])
    seeds = s.SEEDS[:1]
    def predict():
        return {k: out["small"] for k, _, _, out in s.forecast(b, camera, plans, dict(small=small),
                                                               seeds, trees=3)}
    def recall():
        return {k: out for k, _, out, _ in error.predictions(b, camera, query, seeds)}
    base = predict()
    mem = recall()
    b["displacement"].fill(-600.)
    b["flags"][:] = False
    small["displacement"].fill(np.nan)
    small["contact"][:] = 0
    small["flags"][:] = False
    for k, v in predict().items():
        np.testing.assert_array_equal(base[k], v)
    for k, v in recall().items():
        if k != "exact-paired":
            np.testing.assert_array_equal(mem[k], v)
        else:
            assert not np.array_equal(mem[k], v)
    b["split"][:] = "eval"
    with pytest.raises(ValueError):
        s.design(b, camera, seeds)
    with pytest.raises(ValueError):
        next(error.predictions(b, camera, query, seeds))
