"""Test scalar decision invariance, changes in optimal actions and bounds."""
import numpy as np
from memory_decisions import best_shared, loss, distribute, regret


def test_direction_invariance_and_distance_choice():
    candidate = np.array([[[12., 0., 0.], [6., 0., 0.], [-6., 0., 0.]]])
    base = loss(candidate, "direction")
    for scale in (0., .03, .5, 1.):
        w = distribute(loss(scale*candidate, "direction"), base)
        np.testing.assert_array_equal(w, distribute(base))
    # If the arm conveys half the motion, it needs a 12 mm command to move 6 mm.
    assert distribute(loss(candidate, "shift_6"))[0, 0, 1] == 1.
    assert distribute(loss(.5*candidate, "shift_6"))[0, 0, 0] == 1.
    true = loss(.5*candidate, "shift_6")
    assert regret(true, distribute(loss(candidate, "shift_6")))[0, 0] == 3.


def test_zero_multiplier_and_ties():
    a = np.zeros((3, 4, 8))
    np.testing.assert_array_equal(distribute(a), np.full_like(a, .125))
    b = a.copy()
    b[:, :, :2] = -1.
    np.testing.assert_array_equal(distribute(a, b), distribute(b))


def test_bound_agrees_with_exhaustive_grid():
    rng = np.random.default_rng(80201)
    p, y = rng.normal(size=(2, 11, 4, 3))*10.
    y[:3] = p[:3]*np.array([.2, 0., 1.])[:, None, None]
    low = best_shared(p, y)
    np.testing.assert_allclose(low[:3], 0., atol=1.e-7)
    brute = np.min([np.linalg.norm(p*c-y, axis=-1).mean(1) for c in np.linspace(0., 1., 5001)], axis=0)
    assert np.all(low < brute+1.e-7) and np.max(brute-low) < .003
