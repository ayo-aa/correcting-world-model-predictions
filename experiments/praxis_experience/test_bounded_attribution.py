"""Independent scalar checks for retention controls and matched branch logic."""
import numpy as np
import pytest

import bounded_attribution as ba
import bounded_supplement as experiment
import bounded_stream as bs


def test_components():
    z=np.arange(20.)*.5
    data={"learned":z*.6,"scales":z*.1,"learned_read":z*.4,"physical_read":z*.2}
    a,b,c=ba.decompose(data)
    np.testing.assert_allclose(a,z*.15)
    np.testing.assert_allclose(b,z*.35)
    np.testing.assert_allclose(c,z*.10)


def test_paired_candidates_and_controls():
    rng=np.random.default_rng(7923)
    size=(bs.BLOCKS,bs.Q,2,len(ba.METHODS)+len(ba.EXTRA),len(ba.KEYS))
    vals=rng.integers(2,size=size).astype(float)
    s=ba.Paired(bs.design()["goal"],replicates=10)
    out=ba.effect(vals,s,"success")
    labels=list(ba.METHODS)+list(ba.EXTRA)
    for name,group in out.items():
        q=ba.SECTIONS[name]
        for a,b in ba.COMPARE:
            m=group["comparisons"][a+"_minus_"+b]
            matched=vals[:,:,:,labels.index(a),0][:,q]-vals[:,:,:,labels.index(b),0][:,q]
            if max(q)<8:
                matched=np.column_stack([matched[:,j,i%2] for j,i in enumerate(q)])
            assert abs(m["mean"]-np.mean(matched))<1.e-12
            assert m["wins"]==(matched>0).sum() and m["losses"]==(matched<0).sum()


def test_fraction_and_deadline():
    v=np.zeros((3,2,len(experiment.POLICIES),len(ba.KEYS)))
    v[...,ba.KEYS.index("hit")]=-1
    v[...,ba.KEYS.index("command_clipped")]=.022
    ba.validate_outcomes(v)
    v[...,ba.KEYS.index("continuous")]=1
    with pytest.raises(ValueError):
        ba.validate_outcomes(v)


def test_intervened_sensor_consistency():
    rng=np.random.default_rng(44)
    n=2
    m=len(ba.EXTRA)
    u,z,noise=rng.normal(0,.004,(3,n,13,7))
    noise[:,0]=0.
    theta=rng.normal(0,.004,(n,2,m,2,7))
    observed=np.broadcast_to(z[:,None,None,1:],(n,2,m,12,7)).copy()
    late=np.zeros_like(theta)
    for i,j,k in np.ndindex(n,2,m):
        p=experiment.Edit("learned",theta[i,j,k],noise[i])
        for t in range(13):
            p(u[i,t],u[i,min(12,t+1)],z[i,t],np.full(7,.1))
        late[i,j,k]=p.theta
    ba.validate_edits(u,z,noise,theta,observed,late)
    late[0,1,2,0,2]+=.001
    with pytest.raises(AssertionError):
        ba.validate_edits(u,z,noise,theta,observed,late)
