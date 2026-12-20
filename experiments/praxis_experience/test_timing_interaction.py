"""Verify task separation, paired control scoring and the restricted setting mask."""
import numpy as np
import pytest

import timing_interaction as it


def toy():
    rng = np.random.default_rng(46)
    tasks = np.repeat(np.arange(6),4)
    x = rng.normal(size=(len(tasks),8))
    y = rng.integers(0,2,size=(len(tasks),3,5,5)).astype(float)
    return x,y,tasks


def test_holdout_labels_never_change_own_prediction():
    x,y,tasks = toy()
    before,h0 = it.cross_fit(x,y,tasks,"full")
    y[tasks==4] = 1-y[tasks==4]
    after,h1 = it.cross_fit(x,y,tasks,"full")
    for key in before:
        np.testing.assert_array_equal(before[key][tasks==4],after[key][tasks==4])
    assert h0["4"]==h1["4"]


def test_omitted_cells_do_not_affect_restricted_design():
    x,y,tasks = toy()
    p,h = it.fit(x,y,tasks,x,"restricted")
    for s,d in set(it.GRID)-set(it.LIMITED):
        y[:,s,d,:] = np.nan
    q,j = it.fit(x,y,tasks,x,"restricted")
    for key in p:
        np.testing.assert_array_equal(p[key],q[key])
    assert h==j
    assert np.all(p["interaction"][...,3]==0.)
    assert np.all(it.winner(np.zeros((2,5)))==3)
    np.testing.assert_allclose(np.diff(p["state"],axis=1),0.,atol=1.e-12)
    np.testing.assert_allclose(np.diff(p["delay"],axis=0),0.,atol=1.e-12)
    np.testing.assert_allclose(np.diff(np.diff(p["additive"],axis=1),axis=0),0.,atol=1.e-12)


def test_synthetic_state_by_delay_reversal():
    x,y,task = toy()
    x[:] = 0
    x[:,0] = np.tile([-1.,1.],len(x)//2)
    y[:] = 0
    for i,row in enumerate(x):
        for d in range(5):
            y[i,:,d,int(row[0]*(d-2)>0)] = 1
    predictions,_ = it.cross_fit(x,y,task,"full")
    accuracy = {key:it.decisions(s,np.eye(5)[None],y[:,0],it.D).mean()
                for key,s in predictions.items()}
    assert accuracy["interaction"]>accuracy["additive"]
    assert accuracy["interaction"]>=.9


def test_interventions_and_marginalization():
    p = np.eye(5)[None]
    modes = it.memory_modes(p)
    np.testing.assert_array_equal(modes["exchanged"][0].argmax(1),[4,3,2,1,0])
    np.testing.assert_allclose(modes["independent"],.2)
    np.testing.assert_allclose(modes["derangement"][0].diagonal(),0.)
    truth = p
    correct = it.decisions(p,modes["matched"],truth,it.D)
    assert correct.mean()==1.
    assert it.decisions(p,modes["derangement"],truth,it.D).mean()==0.
    assert it.decisions(p,modes["independent"],truth,it.D).mean()==pytest.approx(.2)
    assert it.decisions(p,p,truth,it.D,erased=True).mean()==pytest.approx(.2)


def test_observation_noise_is_paired_within_source():
    a = np.array([[[1]],[[0]],[[1]],[[0]]])
    stat = it.Paired(np.array([0,1]),np.array([0]),repetitions=100)
    result = it.paired(a,a,stat,True)
    assert result["mean"]==result["gains"]==result["losses"]==0
    assert result["interval"]==[0.,0.]


def test_sensor_features_ignore_outcomes_and_padding():
    x = dict(prior_hand=np.zeros((1,7,11)),prior_obj=np.zeros((1,7,2,3)),
             requested=np.zeros((1,6,12,13)),mask=np.array([[1,0]],bool))
    x["prior_obj"][0,-1,0,0] = .02
    x["requested"][0,0,5,0] = .02
    x["requested"][0,0,5,12] = .5
    x["success"] = np.nan
    np.testing.assert_allclose(it.inputs(x),[[.02,0,0,0,.02,0,.5/12,.5]])
