"""Check pixel algebra and conditional ranking against direct images."""
import numpy as np
import pytest

from reliability_scale import overlap, ratio, metric
from reliability_ranking import probabilities, compare
from reliability_check_ranks import count_ordered


def test_image_change_identity():
    rng = np.random.default_rng(43)
    now, forecast, measured = rng.integers(0, 256, (3,2,3,2,5,7,3)).astype(np.float64)
    def loss(a,b):
        return np.square(a-b).mean((-3,-2,-1))
    d = dict(loss=loss(forecast, measured), persistence=loss(now, measured),
             movement=loss(forecast, now))
    alpha = ratio(overlap(d), d["movement"])
    k = alpha[...,None,None,None]
    direct = loss(now+k*(forecast-now),measured)
    np.testing.assert_allclose(metric(d,alpha),direct)
    for v in np.linspace(0.,1.,11):
        assert np.all(direct <= metric(d, np.full_like(alpha,v))+1.e-8)
    np.testing.assert_array_equal(ratio(np.array([-1.,0.,2.,2.]),np.array([1.,0.,1.,4.])),[0.,0.,1.,.5])
    with pytest.raises(ValueError):
        metric(d,alpha+2.)


def test_choice_at_shared_prediction():
    a = np.array([[0,0], [9,3], [4,4]])
    y = np.array([[12,16], [5,3], [8,8]])
    x = np.array([[1,0],[0,1],[0,0]])
    score = compare(a,y,dict(success=x))
    np.testing.assert_allclose(score["credit"], [.5,1.,.5])
    np.testing.assert_allclose(score["saved"], [0,1,0])
    np.testing.assert_allclose(score["opportunity"], [2,1,0])
    np.testing.assert_allclose(score["success_delta"], [0,.5,0])
    with pytest.raises(ValueError):
        probabilities(np.array([[1.,np.nan]]))


def test_integer_rank_with_zero_pairs_and_ties():
    failure = np.array([False,True,True])
    weights = np.array([[2,1,2],[0,1,2],[3,0,0]])
    scores = np.array([2.,2.,3.])
    result = count_ordered(scores,failure,weights)
    np.testing.assert_allclose(result, [5./6.,np.nan,np.nan], equal_nan=True)
