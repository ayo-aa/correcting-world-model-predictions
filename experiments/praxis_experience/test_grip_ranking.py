import numpy as np
import pytest
from grip_ranking import compare,choose
from finger_tail import after
from finger_evidence import classify


def test_start_selection_is_separate_from_direction():
    q=dict(task=np.array(["a","a","b","b"]),scene=np.ones(4))
    s=np.vstack([np.zeros(6),np.ones(6),np.arange(6),np.arange(6)])
    v=np.vstack([np.zeros(6),np.full(6,9),np.arange(6)*1.2,np.arange(6)*1.2])
    x=compare(q,s,v)
    np.testing.assert_allclose(x["start"],[1.,1.,1/6,1/6])
    np.testing.assert_allclose(x["direction"],[0.,1.,1.,1.])
    np.testing.assert_allclose(x["both"],1.)
    np.testing.assert_allclose(x["gain_direction"][:2],0.,atol=1.e-12)
    np.testing.assert_allclose(x["gain_start"][2:],0.,atol=1.e-12)
    random=compare(q,np.ones_like(s),v)
    np.testing.assert_allclose(random["gain_both"].reshape(2,2).mean(1),0.,atol=1.e-12)
    np.testing.assert_array_equal(random["probability_gain"],0.)
    np.testing.assert_array_equal(random["correct"],.5*random["opportunities"])
    with pytest.raises(ValueError):
        choose(np.array([np.nan,1.]))


def test_no_direction_information_when_scores_constant():
    rng=np.random.default_rng(19)
    x=rng.uniform(size=(8,1))
    y=rng.uniform(0.,10.,(8,6))
    q=dict(task=np.repeat("a",8),scene=np.repeat([1,2],4))
    r=compare(q,np.broadcast_to(x,y.shape),y)
    np.testing.assert_allclose(r["pooled"],r["brier"],atol=1.e-10)
    np.testing.assert_allclose(r["gain_direction"],0.,atol=1.e-10)
    np.testing.assert_allclose(r["gain_start"],r["gain_both"],atol=1.e-10)


def test_tail_uses_later_of_two_releases():
    codes=np.zeros((1,3,2,69),np.uint8)
    codes[0,0,0,5:9]=3
    codes[0,0,1,35:41]=1
    codes[0,1,0,68]=2
    xyz=np.zeros(codes.shape+(3,))
    xyz[0,:,1,:,1]=.001*np.arange(69)
    x=after(xyz,codes)
    np.testing.assert_array_equal(x["tick"],[[41,68,68]])
    np.testing.assert_array_equal(x["seen"],[[True,True,False]])
    np.testing.assert_allclose(x["later"],[[27,0,0]])
    result=classify(codes,x["final"],5.)
    assert result["control-any"]["hit"]==1
    assert result["physics-both"]["hit"]==1
    assert result["physics-any"]["hit"]==2
    assert result["physics-any"]["missed"]==1
