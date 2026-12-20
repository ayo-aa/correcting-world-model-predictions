"""Check memory assignment, use of prefix and matched return tests."""
import numpy as np
import pytest
import joint_recall as r
import joint_stream as stream
from recall_rollout import after


@pytest.mark.parametrize("role,blocks",[("select",8),("test",27)])
def test_disjoint_banks(role,blocks):
    m,source,future=stream.plan(role)
    assert m.shape==(blocks*16,2,7) and len(source)==len(future)==len(m)
    assert np.isfinite(m).all() and len(np.unique(m,axis=0))==len(m)
    for bank in m.reshape(-1,8,2,7):
        assert (np.abs(bank[:,0]).sum(1)==0).sum()==2
        assert (np.abs(bank[:,1]).sum(1)==0).sum()==2
    if role=="test":
        assert np.all(np.bincount(future.ravel())==24)
        assert np.all(np.bincount(source)==18)
        assert all(len(set(row//6))==3 for row in future)
    banks=r.banks(m)
    hit,slot=r.labels(len(banks))
    repeat=m.repeat(3,axis=0)
    np.testing.assert_array_equal(banks[hit,slot[hit]],repeat)
    assert not np.any(np.all(banks[~hit]==repeat[:,None],axis=(-1,-2)))
    assert not (hit[::2]==hit[1::2]).any()


def test_order_and_future_invariance():
    rng=np.random.default_rng(151)
    x=rng.normal(0.,.007,(9,13,7))
    y=rng.normal(0.,.003,x.shape)
    a=r.banks(stream.plan("select")[0])[:18]
    w=dict(memory=.003,novel=.002)
    z=r.recall(*r.prefix_pair((x,y),2),a,w)
    x[:,3:]=rng.normal(7.,100.,x[:,3:].shape)
    y[:,3:]=rng.normal(-5.,100.,x[:,3:].shape)
    future=r.recall(*r.prefix_pair((x,y),2),a,w)
    for old,new in zip(z,future,strict=True):
        np.testing.assert_array_equal(old,new)
    shuffled=r.recall(*r.prefix_pair((x,y),2),a[:,::-1],w)
    np.testing.assert_allclose(z[0],shuffled[0],rtol=0.,atol=3.e-14)
    assert np.any(z[0]!=z[2])
    np.testing.assert_array_equal(z[1][::2],z[1][1::2])


def test_both_prior_masses_are_equal_without_evidence():
    for n in (1,2,4,8):
        probabilities=np.exp(r.posterior(np.zeros((7,n)),np.zeros(7)))
        np.testing.assert_allclose(probabilities[:,-1],.5)
        np.testing.assert_allclose(probabilities[:,:-1],.5/n)


@pytest.mark.parametrize("k",[2,12])
def test_activation_after_measurements(k):
    a=np.ones(7)
    policy=after(k,np.stack((.01*a,.05*a)))
    for i in range(k):
        np.testing.assert_array_equal(policy(a,a,a,a),np.zeros_like(a))
    np.testing.assert_array_equal(policy(a,a,a,a),-.01*a)
