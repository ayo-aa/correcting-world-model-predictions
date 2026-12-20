import numpy as np
import torch
from timing_memory import requests, direct, counts, readout
from timing_behavior import potential, choose_fixed
from paired_layouts import Paired


def test_queue_and_pinches():
    torch.manual_seed(1729)
    x = (torch.randn(5,6,13),torch.randn(5,7,11),None,None,None,torch.randn(5,12,13))
    candidates = requests(x)
    hand = candidates[torch.arange(5),torch.arange(5)]
    expected = x[0][4,-4,:3] - x[1][4,-1,:3]
    torch.testing.assert_close(hand[4,0]/20., expected)
    for light in (True,False):
        torch.testing.assert_close(direct(x,hand,light),torch.arange(5))


def test_readout_rounds_and_caps_on_both_ends():
    fitted = dict(center=torch.zeros(1),scale=torch.ones(1),weights=torch.ones(1,dtype=torch.double))
    latent = torch.tensor([-8.,-1.,.15,1.31,8.]).reshape(5,1,1)
    torch.testing.assert_close(readout(latent,fitted),torch.arange(5))


def test_uniform_first_average():
    selection = np.array([[.5,.5],[1.,0.]])
    p = np.zeros((2,5,3),dtype=int)
    p[1,:,0] = 3
    q = counts(selection,p)
    np.testing.assert_allclose(q[0,:,3],1./6.)
    np.testing.assert_allclose(q[1,:,0],1.)
    np.testing.assert_allclose(q.sum(2),1.)


def test_validation_excludes_training():
    y = np.zeros((136,4,5))
    y[:120,:,2] = 1.
    y[120:,:,4] = 1.
    rows = [dict(role=("fit" if i<120 else "select")) for i in range(len(y))]
    assert choose_fixed(y, rows) == 4


def test_independent_resampling_and_unbalanced_groups():
    test = Paired([0,0,1],[0,1,1],repetitions=2000)
    x = np.zeros((3,3))
    x[-1,0] = 1.
    assert test.mean(x) == .25
    assert test.interval(x) == [.25, .25]
    x[:2,:] = np.array([[1.],[2.]])
    assert test.interval(x)[0] < test.mean(x) < test.interval(x)[1]


def test_hindsight_requires_incompatible_actions():
    x = np.zeros((2,3,5))
    x[0,:,0] = 1
    x[1,np.arange(3),np.arange(3)] = 1
    stats = potential(x)
    assert stats["full"] == 6 and stats["common"] == 4
