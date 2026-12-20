"""Check ranking, ties, and paired changes independently of the simulator."""
import numpy as np
import pytest
from risk_order import fixed_order, TOLERANCES, FIELDS


def test_ordering_marginals_and_first_tie():
    x = np.broadcast_to(np.array([[5.,7.], [4.,6.], [4.,6.], [7.,9.]]), (1,7,4,2))
    y = np.broadcast_to(np.array([3.,5.,3.,8.]), (1,7,4))
    p = np.full((1,2), .5)
    c = np.array([[True, False, False]])
    z = fixed_order(x, p, y, c)
    def result(key, t=1.):
        return z[0,TOLERANCES.index(t),:,FIELDS.index(key)]
    np.testing.assert_allclose(result("predicted"), [0.,0.,1.])
    np.testing.assert_allclose(result("observed"), [1.,0.,1.])
    np.testing.assert_allclose(result("observed",2.), [0.,0.,1.])
    np.testing.assert_allclose(result("tied_observed"), .5)
    np.testing.assert_allclose(result("independent",.5), [.25,.25,.75])
    np.testing.assert_allclose(result("contact"), [1.,0.,0.])
    np.testing.assert_allclose(result("ties"), 1.)
    with pytest.raises(ValueError):
        fixed_order(x, p*2, y, c)
