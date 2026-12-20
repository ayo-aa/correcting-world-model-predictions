"""Check forecast isolation, aggregation and the two selection rules."""
import numpy as np
import pytest

import decision_memory as m
import decision_trial as trial


def sample(pair, n=24):
    rng = np.random.default_rng(3)
    y = rng.normal(size=(n,2 if pair else 1,3))
    fc = y+np.arange(n)[:,None,None]*np.ones_like(y)
    return m.Training(fc,y,rng.normal(size=(n,4)),np.arange(n)+1,n,7,"test")


def test_leaf_average_handles_later_requests():
    data = sample(True,12)
    memory = m.fit(data,3)
    directions = np.eye(3)*5.
    values = m.delta_cost(data.reading,directions,False)
    got = memory.apply(data.features[:2],values)
    expected = np.average(values,weights=data.weight,axis=0)
    np.testing.assert_allclose(got,np.broadcast_to(expected,got.shape))
    np.testing.assert_allclose(memory.apply(data.features[:2],np.ones((12,1))),1.)
    with pytest.raises(ValueError):
        memory.apply(data.features,values[:-1])


@pytest.mark.parametrize("pair",[True,False])
def test_memory_excludes_malformed_labels(pair):
    data = sample(pair)
    model = m.fit(data,3)
    assert data.paired == pair
    assert model.rows == 24
    data.weight[1] = 0
    with pytest.raises(ValueError):
        m.fit(data,3)


def test_offsets_remove_common_displacement():
    rng=np.random.default_rng(73)
    y=rng.normal(size=(12,2,3))
    z=rng.normal(size=(12,1,3))
    g=5.*np.eye(3)
    np.testing.assert_allclose(m.delta_cost(y+z,g,True),m.delta_cost(y,g,True),atol=1.e-9)
    assert not np.allclose(m.delta_cost(y+z,g,False),m.delta_cost(y,g,False))


def test_choice_can_decline_a_forecast_gain():
    base = np.array([0.,-2.,-3.])[None,:,None,None]
    cost = np.array([0.,-1.,4.])[None,:,None,None]
    rows = dict(base=base,corrected=cost,point=base,empirical=cost)
    choices,flags = trial.choose(rows,[0,1])
    assert not flags["corrected"].item()
    assert choices["point"][:,2].item()==1.
    assert choices["corrected"][:,1].item()==1.
    assert choices["fixed"][:,1].item()==1.
    truth = np.array([10.,6.,12.])[None,:,None,None]
    result = trial.score(rows,truth,np.ones((1,1),bool),[0,1])
    assert result["bad"].item()==6.
    assert result["corrected_bad"].item()==0.
    assert result["best_gate"].item()==6.


def test_ties_do_not_change_the_movement():
    scores = np.zeros((2,4,3,1))
    out,flags = trial.choose({k:scores.copy() for k in ("base",*trial.METHODS)},[0,1])
    for prob in out.values():
        np.testing.assert_array_equal(prob[:,0],1.)
    for flag in flags.values():
        assert not np.any(flag)


def test_original_outcome_cannot_enter_one_exposure_training():
    data=sample(False)
    data.forecast=np.concatenate([data.forecast,data.forecast],1)
    with pytest.raises(ValueError):
        m.fit(data,3)


def test_goals_cover_unseen_directions_and_radii():
    g,slices = trial.targets()
    assert g.shape==(34,3)
    for key,s in slices.items():
        np.testing.assert_allclose(m.length(g[s]),int(key))
        np.testing.assert_allclose(g[s].mean(0),0.,atol=1.e-8)
        count = np.count_nonzero(g[s],axis=1)
        np.testing.assert_array_equal(count,1 if int(key) in trial.DISTANCES else 3)
