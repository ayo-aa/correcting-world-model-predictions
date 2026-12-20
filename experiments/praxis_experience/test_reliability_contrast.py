"""Independent checks of image-plane decision utility and information access."""
import numpy as np
import pytest

from reliability_contrast import (directed,decomposition,endpoints,bodies,measure,command_free)
from reliability_objects import change,observations,assess,revise
from reliability_transfer import state_features


def test_directional_value_by_enumeration():
    rng = np.random.default_rng(192)
    guess,truth = rng.normal(size=(2,13,2))
    gain,opportunity,credit = directed(guess,truth)
    theta = (np.arange(60000)+.5)*2.*np.pi/60000.
    directions = np.column_stack([np.cos(theta),np.sin(theta)])
    forecast,actual = [np.einsum("ki,ji->kj",v,directions) for v in (guess,truth)]
    np.testing.assert_allclose(gain,.5*(np.sign(forecast)*actual).mean(1),atol=3.e-5)
    np.testing.assert_allclose(opportunity,.5*abs(actual).mean(1),atol=1.e-8)
    np.testing.assert_allclose(credit,((forecast*actual)>0).mean(1),atol=4.e-5)
    np.testing.assert_allclose(directed(-truth,truth)[0],-opportunity)
    a,b,c = directed(guess*0.,truth)
    np.testing.assert_allclose(a,0.)
    np.testing.assert_allclose(b,opportunity)
    np.testing.assert_allclose(c,.5)


def test_mean_and_difference_are_distinct():
    truth = np.array([[-1.,0.],[1.,0.]])
    total,center,diff = decomposition(truth*0,truth)
    np.testing.assert_allclose([total,center,diff], [1,0,4])
    p = truth+np.array([2.,0.])
    np.testing.assert_allclose(decomposition(p,truth),[4,4,0])
    with pytest.raises(ValueError):
        decomposition(p[0],truth)


def test_track_observability_and_evaluator():
    present = np.ones((2,3,8))
    later = np.ones((2,3,3,8))
    later[:,:,:,1:3] += np.array([2.,3.])
    later[0,0,0,0] = 0.
    dx,ok = change(present,later)
    np.testing.assert_array_equal(dx[0,0,0],0.)
    assert ok.sum()==17
    read = observations((present,later,later))
    np.testing.assert_array_equal(read["a"],read["b"])
    truth = (dx,np.ones(ok.shape),ok)
    score = assess(dx,truth,ok)
    np.testing.assert_array_equal(score["euclidean"],0.)
    np.testing.assert_allclose(score["norm"],np.sqrt(13.))


def test_preserve_first_and_alternative_histories():
    d = dict(task=np.repeat("t",10),scene=np.repeat([1,2],5),call=np.tile(np.arange(5),2))
    x = np.ones((10,3,3))
    y = dict(a=x.copy(),b=x.copy())
    c = dict(visual=.5*x)
    prior = np.ones(3)*30.
    initial = revise(d,c,y,prior)
    y["a"][3:5] = 0.
    late = revise(d,c,y,prior)
    np.testing.assert_array_equal(initial[0], late[0])
    np.testing.assert_array_equal(initial[1], late[1])
    np.testing.assert_array_equal(initial[2][:4], late[2][:4])
    assert np.any(initial[2][4]!=late[2][4])


def test_name_map_and_missing_bodies():
    np.testing.assert_array_equal(bodies(["button"]),[0,-1,-1])
    np.testing.assert_array_equal(bodies(["green_block","red_cube","yellow_block"]), [1,0,-1])
    with pytest.raises(ValueError):
        bodies(["red_cube","button"])
    x = np.zeros((5,25,2,3))
    x[...,0] = .51
    x[1,1:,0,0] += .01
    x[0,1:,1,2] += .2
    y,xyz,keep=endpoints(x,["red_cube","yellow_block"])
    row=measure(
        y[None]*0,y[None],xyz[None],keep[None],(0,1))
    np.testing.assert_array_equal(row["active"],1.)
    np.testing.assert_array_equal(row["progress"],0.)
    np.testing.assert_allclose(row["difference"],2.*row["total"])
    np.testing.assert_allclose(row["difference"],4.*row["center"])


def test_restrict_video_inputs():
    d=dict(call=np.array([1,1]),palm=np.zeros((2,8)),commands=np.zeros((2,18,13)),
           now=np.zeros((2,14,52,3)),guess=np.zeros((2,3,14,52,3)),movement=np.zeros((2,3,2)))
    d["palm"][:,3] = 1.
    d["commands"][0,:,0] = .05
    x,_=state_features(d)
    assert not np.array_equal(*x["command"])
    video=command_free(x,np.ones((2,3,8)),np.ones((2,3,3,8)))
    np.testing.assert_array_equal(*video)
