import numpy as np
import pytest

from native_tempo import timing,reflect,schedule,compare_taps,CELLS


def test_no_shift_at_endpoints_or_for_still_video():
    z=np.ones((1,192,6,2,3),dtype="f4")
    np.testing.assert_array_equal(timing(z),np.zeros_like(z))
    z*=np.arange(6)[None,None,:,None,None]
    d=timing(z)
    np.testing.assert_array_equal(d[:,:,[0,-1]],0.)
    assert (d[:,:,1:5]>0).all()
    np.testing.assert_allclose(timing(z,1.),.5*d)
    with pytest.raises(ValueError):timing(z[:,:,:5])


def test_sham_and_temporal_pairs_preserve_strength():
    rng=np.random.default_rng(8054)
    z=rng.normal(size=(1,192,6,2,3)).astype("f4")
    c=schedule(z,.6*z,852)
    assert tuple(c)==CELLS and c["reference"] is None
    for label in ("first","final","sham","final_sham","half","double"):
        np.testing.assert_array_equal(c[label+"_plus"],-c[label+"_minus"])
    for label,control in (("first","sham"),("final","final_sham")):
        x,y=c[label+"_plus"],c[control+"_plus"]
        np.testing.assert_array_equal(np.abs(x),np.abs(y))
        np.testing.assert_array_equal(x,reflect(y,852))
        assert np.sum(np.any(x!=y,axis=(0,2,3,4)))==96
    np.testing.assert_array_equal(c["first_plus"],c["repeat"])


def test_layer_correspondence():
    rng=np.random.default_rng(64)
    a=rng.normal(size=(2,8,6,16))
    r=compare_taps(-.5*a,a)
    np.testing.assert_allclose(r[0],-1.)
    np.testing.assert_allclose(r[1],1.5)
