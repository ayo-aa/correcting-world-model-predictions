"""Check chronology, negative controls and information flow."""
import numpy as np
import pytest

import carry_error as m
import carry_score
from reuse_error import reading, transfer_gain, history


def records():
    n=2
    z=np.zeros((n,3,2))
    q=dict(forecast=z.copy(), visual=z.copy(), near=np.zeros((n,3)), grip=np.zeros((n,3)),
           visible=np.ones((n,3),bool), arm=z.copy())
    q["arm"][:,:,0]=2.
    y=z.copy()
    y[:,:,0]=1.
    prev=m.previous(q,y,np.ones((n,3),bool),np.arange(n))
    q["arm"][:,:,0]=0.
    q["arm"][:,:,1]=5.
    return prev,q


def test_past_is_immutable_and_cannot_read_fresh_outcome():
    last,new=records()
    r,ok,d=m.vectors(last,new)
    np.testing.assert_allclose(r[...,0],1.)
    assert ok.all()
    np.testing.assert_allclose(d["residual"][...,0],r)
    np.testing.assert_allclose(d["residual"][...,3],np.broadcast_to([0.,2.],r.shape))
    np.testing.assert_allclose(d["forecast"],0.)
    with pytest.raises(ValueError):
        m.vectors(last,{**new,"measured":last["measured"]})
    with pytest.raises(ValueError):
        m.current({**new,"measured":last["measured"]},[0])
    last["tracked"][:]=False
    for a in m.vectors(last,new)[2].values():
        np.testing.assert_allclose(a,0.)


def test_motion_carryover_and_reset_gain():
    last,new=records()
    r=last["measured"]
    _,_,_,a=transfer_gain(r,3.*r,last["tracked"],np.ones(2))
    assert a==1.
    _,_,_,a=transfer_gain(r,-r,last["tracked"],np.ones(2))
    assert a==0.
    _,_,_,a=transfer_gain(r,.7*r,last["tracked"],np.ones(2))
    np.testing.assert_allclose(a,.7)
    with pytest.raises(ValueError):
        transfer_gain(r*0,r,last["tracked"],np.ones(2))
    beta={k:np.zeros(x.shape[-1]) for k,x in m.vectors(last,new)[2].items()}
    model=m.Model(None,-.1,beta)
    beta["residual"][3]=1.
    result=model.predict(last,new,last)
    np.testing.assert_allclose(result["fitted"],-.1*r)
    np.testing.assert_allclose(result["copy"],r)
    np.testing.assert_allclose(result["residual"][...,1],2.)
    np.testing.assert_allclose(result["forecast"],0.)


def test_chronology_and_exchange():
    test=dict(task=np.array(["p","p","t","p","p","p"]),scene=np.array([1,2,1,1,2,2]),
              call=np.array([4,3,3,3,5,6]))
    np.testing.assert_array_equal(m.pairs(test),[[3,4],[0,5]])
    with pytest.raises(ValueError):
        m.pairs({k:a[[1,1]] for k,a in test.items()})
    with pytest.raises(ValueError):
        carry_score.exchange(test["task"],test["scene"],test["call"])
    idx=np.array([0,1,3,4,5])
    t,s,c=[test[key][idx] for key in ("task","scene","call")]
    donors=carry_score.exchange(t,s,c)
    assert (s[donors]!=s).all()
    np.testing.assert_array_equal(t[donors],t)


def test_visibility_and_sign():
    start=np.zeros((1,3,8))
    start[:,:,0]=1
    end=start.copy()
    end[0,0,1:3]=[1.,-3.]
    end[0,1,0]=0
    y,ok=reading(start,end)
    np.testing.assert_array_equal(ok,[[True,False,True]])
    np.testing.assert_array_equal(y[0,0],[1.,-3.])
    dx,_,_=history(start,end,np.ones_like(y),np.ones((1,8)))
    np.testing.assert_array_equal(dx[0],[[0.,-4.],[0.,0.],[-1.,-1.]])
    bad=start.copy()
    bad[0,1,2]=np.inf
    with pytest.raises(ValueError):
        reading(bad,end)


def test_fit_and_zero_query():
    prev,now=records()
    z,valid,x=m.vectors(prev,now)
    b=m.fit_rule(x["residual"],z,valid,np.ones(2))
    np.testing.assert_allclose(b[0],6./(6.+m.RIDGE))
    np.testing.assert_allclose(b[1:],0.)
    with pytest.raises(ValueError):
        m.fit_rule(x["motion"],z,~valid,np.ones(2))
