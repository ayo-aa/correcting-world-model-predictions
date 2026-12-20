"""Check the error decomposition on nonuniform and constant predictions."""
import numpy as np
import pytest

import practice_bias as bias


def test_components():
    y=np.array([False,True,True,False,True,False])[:,None]
    p=np.array([[0.,.8,.9,.1,1.,.3],[.4]*6,[1.,0.,0.,1.,0.,1.]])[:,:,None]
    q={"split":np.array(["held"]*6),"scene":np.array([0,1,0,1,0,1]),
       "task":np.array(list("aabbcc"))}
    m,ids=bias.grouped(q,p,y)
    assert len(ids)==3
    c=dict(zip(bias.METRICS,bias.components(m.mean(1)).T,strict=True))
    np.testing.assert_allclose(c["level"],(p-y).mean((1,2))**2)
    np.testing.assert_allclose(c["centered"],(p-y).var((1,2)))
    np.testing.assert_allclose(c["linear"][1:],[.25,.25])
    np.testing.assert_allclose(c["event"],(((p-y)**2)*y).mean((1,2)))
    d=bias.resample({"a":m,"b":m},pairs=(("a","b"),),draws=100)
    np.testing.assert_allclose(d["a"]["level"]["mean"],((p-y).mean((1,2))**2).mean())
    assert d["a__minus__b"]["brier"]["interval"]==[0.,0.]


def test_invalid_probability():
    with pytest.raises(ValueError):
        bias.grouped({},np.ones((1,4,2))*1.1,np.ones((4,2),bool))
