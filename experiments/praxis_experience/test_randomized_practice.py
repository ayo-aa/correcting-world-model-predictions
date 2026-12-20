"""Check adaptive propensities, measurement access and predictive information."""
import numpy as np
import pytest
from types import SimpleNamespace
import randomized_practice as randomize


def test_information():
    a=np.array([0.,1.,0.,1.])
    b=np.array([0.,0.,1.,1.])
    loc=np.array([0,1,2,3,3])
    task=np.array([0,0,1,1,1])
    table=np.stack([a,a,b,1.-a,b],axis=1)
    bald,other,cross=randomize.utility(table,loc,task)
    np.testing.assert_allclose(bald,np.log(2.))
    np.testing.assert_allclose(other[0],np.log(2.)*(1.+.5)/3.)
    np.testing.assert_allclose(cross,np.log(2.)*np.array([.25,.25,0,1,0.]),atol=1.e-14)
    no_contrast=randomize.utility(np.ones_like(table),loc,task)
    np.testing.assert_allclose(no_contrast,0.)
    with pytest.raises(ValueError):
        randomize.utility(table,loc,np.zeros(len(loc),int))


def test_reweight():
    p,top=randomize.propensity(np.array([1.,2.,2.,0.]))
    np.testing.assert_array_equal(top,[False,True,True,False])
    np.testing.assert_allclose(p,[.125,.375,.375,.125])
    y=np.array([0.,1.,1.,1.])
    baseline=np.array([.9,.5,.1,.2])
    corrected=baseline.mean()+(y-baseline)/(4.*p)
    assert np.isclose(p@corrected,y.mean())
    assert not np.isclose(p@y,y.mean())
    with pytest.raises(ValueError):
        randomize.propensity(y,1.)


def test_frequency():
    z=np.zeros(4,bool)
    h=randomize.Observed(np.arange(4),np.full(4,2),np.full(4,.5),z,
          np.full(4,.5),np.full(4,.5),np.array([1,1,1,0],bool),np.array([1,0,0,0],bool))
    assert np.isclose(h.frequency(),1./3.)
    h.event[-1]=True
    with pytest.raises(ValueError):
        h.frequency()


def test_shift():
    p=np.array([0.,.01,.4,.9])
    w=np.array([.3,.2,.1,.4])
    for target in (0.,.03,.3,.8,.95,1.):
        u=randomize.shifted(p,w,target)
        post=np.clip(p+u,0.,1.)
        assert np.isclose(w@post,target)
        assert np.all(np.diff(post)>=0.)


def test_access_and_recovery():
    t=np.repeat(np.arange(2),510)
    s=np.tile(np.arange(510)%32,2)
    visits=[]
    def read(rows,kind):
        if len(rows)!=8 or np.intersect1d(visits,rows).size:
            raise ValueError("Repeated row")
        visits.extend(rows.tolist())
        y=np.zeros((8,2,3))
        y[:,1,0]=(rows%7)*1.5
        return rows,y
    r=np.random.default_rng(1994)
    table=SimpleNamespace(core=r.normal(size=(1020,1,5)),
                          alternative=r.normal(size=(1020,1,4,3)))
    first=None
    for k in ("random","fixed","cross","permuted"):
        visits.clear()
        a=randomize.acquire(table,t,s,10,0,k,read)
        np.testing.assert_array_equal(visits,a.rows)
        assert len(set(zip(t[a.rows],s[a.rows])))==64
        if k=="random":
            first=a.rows[:16]
            np.testing.assert_allclose(a.ratio(),1.)
            assert np.isclose(a.frequency(),a.event.mean()+np.mean(a.average-a.selected))
        np.testing.assert_array_equal(a.rows[:16],first)
        assert np.max(a.ratio())<=2.+1.e-12
