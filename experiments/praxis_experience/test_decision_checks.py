"""Keep the commanded-change rate fixed in selection comparisons."""
import numpy as np
import pytest
from decision_checks import match, rate_comparison


def test_matched_random_and_ranked_controls():
    free=np.array([True,True,False,True,True])[None,:,None]
    learned=np.array([True,False,False,True,False])[None,:,None]
    predicted=np.array([1.,3.,9.,1.,1.])[None,:,None]
    chance,ranked = match(free,learned,predicted)
    np.testing.assert_allclose(chance[0,:,0],[.5,.5,0.,.5,.5])
    np.testing.assert_allclose(ranked[0,:,0],[1./3.,1.,0.,1./3.,1./3.])


def test_no_alternative_never_counts_as_a_change():
    free = np.zeros((2,5,3),bool)
    draw,top = match(free,free,np.ones_like(free,float))
    assert not np.any(draw) and not np.any(top)
    with pytest.raises(ValueError):
        match(free,~free,np.zeros_like(free,float))


def test_fit_state_color_radii_can_use_different_rates():
    rng = np.random.default_rng(98532)
    for n in (6,8):
        base = rng.normal(size=(5,47,n,3))
        score = rng.normal(size=base.shape)
        a,b,results = rate_comparison(base,score)
        for prob in (a,b):
            np.testing.assert_allclose(prob.sum(1),1.)
        count = results["corrected"].sum(1)
        for name in ("chance","ranked"):
            np.testing.assert_allclose(results[name].sum(1),count)
        np.testing.assert_array_equal(results["disagree"],results["extra"]|results["omitted"])
