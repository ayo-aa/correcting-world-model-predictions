"""Verify the design, paired histories, eviction semantics and masked probabilities."""
from __future__ import annotations
import numpy as np
import pytest
import bounded_stream as stream
import bounded_store as memory


def test_assignments():
    a=stream.design()
    n=len(a["key"])
    assert n==648
    r=np.arange(n)[:,None]
    p=a["pos"]
    assert np.all(p[:,0]<p[:,1]) and np.all(p[:,1]<12)
    assert np.all(a["key"][r,p]==a["target"][:,None])
    assert np.all(a["key"][:,12:]!=a["target"][:,None])
    assert np.all(np.diff(a["practice"][r,p]//12,axis=1)!=0)
    np.testing.assert_array_equal(a["practice"][r,p],a["practice"][:,-2:])
    np.testing.assert_array_equal(a["support"][r,p],a["query"][:,[0,2]])
    np.testing.assert_array_equal(a["support"][:,-2:],a["query"][:,[1,3]])
    np.testing.assert_array_equal(a["query"][:,:2],a["query"][:,4:6])
    assert not np.any(a["query"][:,-1])
    for column in a["goal"].T:
        assert np.all(np.bincount(column)==6)
    assert all(len(set(row[:6]//12))==3 for row in a["goal"])
    assert np.all(a["goal"][:,:8:2]==a["goal"][:,1:8:2])
    assert np.all((a["query"][:,0:2]==0)==(a["query"][:,6:8]==0))
    assert np.all(np.any(a["query"][:,0:2]!=a["query"][:,6:8],axis=(2,3)))


def test_eviction_with_late_write():
    counts=np.array([[2,1,2,2,1,2,2,2]],np.int8)
    times=np.array([[6,16,3,8,17,13,15,11]],np.int8)
    memory.write(np.zeros((1,8,2,7)),counts,times,np.ones((1,2,7)),18,np.eye(9)[-1:])
    assert times.tolist()==[[6,18,3,8,17,13,15,11]]
    assert counts.tolist()==[[2,1,2,2,1,2,2,2]]


def test_vectorized_writes_match_scalar():
    r=np.random.default_rng(9182)
    n,width=36,8
    values=np.zeros((n,width,2,7))
    counts=np.zeros((n,width),np.int8)
    times=np.full((n,width),-1,np.int8)
    scalar=[[] for _ in range(n)]
    for t in range(90):
        prob=np.zeros((n,min(t,width)+1))
        new=r.normal(size=(n,2,7))
        for i,slots in enumerate(scalar):
            j=-1 if not slots or r.random()<.7 else int(r.integers(len(slots)))
            prob[i,j]=1.
            if j>=0:
                slots[j]=(slots[j][0]+1,t,new[i].copy())
            elif len(slots)==width:
                ix=min(range(width),key=lambda k:slots[k][:2])
                slots[ix]=(1,t,new[i].copy())
            else:
                slots.append((1,t,new[i].copy()))
        memory.write(values,counts,times,new,t,prob)
        for i,slots in enumerate(scalar):
            assert counts[i,:len(slots)].tolist()==[s[0] for s in slots]
            assert times[i,:len(slots)].tolist()==[s[1] for s in slots]
            np.testing.assert_array_equal(values[i,:len(slots)],np.array([s[2] for s in slots]))


def test_invalid_merge_fails():
    with pytest.raises(ValueError,match="empty slot"):
        memory.write(np.zeros((1,2,2,7)),np.array([[2,0]]),np.array([[1,-1]]),
                     np.ones((1,2,7)),2,np.array([[0.,1.,0.]]))


def test_empty_entries_have_no_mass():
    # Cold starts can leave unused slots when the same arm returns immediately.
    u=np.zeros((2,3,7))
    m=np.zeros((2,3,2,7))
    occupied=np.array([[True,True,False],[True,False,False]])
    p=memory.score("scales",[],u,u,m,occupied)
    assert np.all(p[:,:-1][~occupied]==0.) and np.allclose(p.sum(1),1.)
