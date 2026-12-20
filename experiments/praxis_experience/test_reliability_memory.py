"""Prove that later observations cannot enter an earlier reliability correction."""
import numpy as np
import pytest

from reliability_memory import memory, episodes


def check_inputs(n):
    x = np.ones((n,3,2))
    return dict(movement=x.copy(), persistence=x.copy(), loss=x.copy()), x*.5, np.ones((3,2))


def test_own_and_swapped_histories():
    z,a,p = check_inputs(9)
    z["loss"][0] += .6
    def read():
        return memory(z,a,np.arange(3),[[6,7,8]],p,6)
    result = read()
    np.testing.assert_allclose(result["first"], .425)
    np.testing.assert_allclose(result["other"], .5)
    z["loss"][4:] -= .5
    late = read()
    for k in ("static","first","online","last"):
        np.testing.assert_array_equal(late[k][:,:2],result[k][:,:2])
    assert np.any(late["online"][:,2]!=result["online"][:,2])
    np.testing.assert_array_equal(late["first"],result["first"])
    with pytest.raises(ValueError):
        memory(z,a,np.arange(3),[[5,6,7]],p,6)


def test_no_branch_feedback():
    z,a,p = check_inputs(7)
    out = memory(z,a,np.array([0]),[[5],[6]],p,5,True)
    z["loss"][1:5] *= 2.
    new = memory(z,a,np.array([0]),[[5],[6]],p,5,True)
    for k in new:
        np.testing.assert_array_equal(new[k], out[k])
    b = dict(task=np.repeat(["a","b"],24),scene=np.tile(np.repeat(np.arange(3),8),2),
             call=np.tile(np.repeat([3,4],4),6))
    for test,ix,first,donors,n in episodes(b, True):
        np.testing.assert_array_equal(ix[first]%8, 0)
        np.testing.assert_array_equal(ix[donors]%8, 0)
        np.testing.assert_array_equal(test%8, np.arange(4,8))
        assert n == 5
        assert len(np.unique(b["task"][ix])) == 1
        assert set(b["scene"][test]).isdisjoint(b["scene"][ix[donors]].ravel())
