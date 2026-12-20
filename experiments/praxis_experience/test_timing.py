import numpy as np
import pytest

from timing_probe import M,phases,alignment,perturb


def test_vary_timing_with_identical_endpoints():
    early,late=phases()
    assert early[0]==late[0]==0 and early[-1]==late[-1]==M-1
    np.testing.assert_array_equal(early+late,2*np.arange(M))
    assert np.all(early>=late) and np.all(np.diff(early)>=0) and np.all(np.diff(late)>=0)
    assert np.max(early-late)==4


def test_negative_intervention_matches_amplitude():
    rng=np.random.default_rng(71)
    a,b=rng.normal(size=(2,1,192,6,4,8)).astype("f4")
    c,d=perturb(a,b,894)
    np.testing.assert_allclose(c+d,a+b,atol=1.e-6)
    np.testing.assert_allclose(np.linalg.norm(c-d),np.linalg.norm(a-b),rtol=1.e-5)
    np.testing.assert_allclose(np.abs(c-d),np.abs(a-b),atol=1.e-6)
    assert not np.allclose(c,a)
    np.testing.assert_array_equal(perturb(a,b,894)[0],c)


def test_semantic_effect_has_sign():
    x=np.zeros((M,3));x[:,0]=.002
    np.testing.assert_allclose(alignment(-x,x),[-1,-1,2,2,4])
    np.testing.assert_allclose(alignment(.25*x,x),[.25,1,.5,2,1.5])
    with pytest.raises(ValueError):alignment(x,0.*x)
