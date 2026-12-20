"""Decision variance tests using independent finite differences and dense inverses."""
import numpy as np
import pytest

import joint_choose as choose
import joint_identify as identify


def inputs(n=4):
    rng = np.random.default_rng(50)
    q = rng.normal(0., .01, size=(n,6,13,7)).cumsum(2)
    q -= q[:, :, :1].copy()
    initial = rng.normal(0., .002, size=(n,7))
    reference = rng.normal(.007, .02, size=(120,13,7)).cumsum(1)
    theta = np.stack((rng.uniform(-.012,.012,(n,7)), rng.uniform(-.4,.6,(n,7))), 1)
    return q, initial, reference, theta


def test_analytic_sensitivities_equal_predictor_derivatives():
    q, initial, _, theta = inputs()
    jac = choose._sensitivities(q, initial, theta)
    assert jac.shape == (4,6,12,7,2)
    for parameter in (0,1):
        shift = np.zeros_like(theta)
        shift[:, parameter] = 1.e-6
        plus = identify.predict(q, initial[:,None], (theta+shift)[:,None])
        minus = identify.predict(q, initial[:,None], (theta-shift)[:,None])
        np.testing.assert_allclose(jac[...,parameter], (plus-minus)/2.e-6, atol=2.e-10)


@pytest.mark.parametrize("second,relinearize", [(False,False),(True,False),(True,True)])
def test_compare_with_full_inverse_and_direct_future_edit_variance(second, relinearize):
    q, initial, ref, fitted = inputs()
    prior = np.zeros_like(fitted)
    prior[:,1] = .1
    theta = fitted if relinearize else prior
    jac = choose._sensitivities(q, initial, theta)
    reference = 1.5*np.diff(ref, axis=1)
    expected = np.zeros((len(q),6))
    for n in range(len(q)):
        for a in range(6):
            for j in range(7):
                X = jac[n,a,:,j]
                if second:
                    X = np.vstack((jac[n,0,:,j],X))
                precision = np.diag([3/.012**2,12])+X.T@X/.001**2
                cov = np.linalg.inv(precision)
                v = reference[:,:,j].ravel()
                load = np.column_stack((-np.ones_like(v),v))
                expected[n,a] += np.mean(((load@cov)*load).sum(1))
    arg = fitted if relinearize else None
    result = choose.risk(q,initial,ref,second=second,theta=arg)
    np.testing.assert_allclose(result,expected,rtol=1.e-12,atol=0.)
    selected = choose.choose_second(q,initial,ref,arg) if second else choose.choose(q,initial,ref)
    np.testing.assert_array_equal(selected,expected.argmin(1))


def test_near_stationary_commands_and_repeat_as_a_real_candidate():
    q = np.zeros((1,6,13,7))
    initial = np.zeros((1,7))
    ref = np.broadcast_to(.02*np.arange(13)[None,:,None],(120,13,7))
    assert choose.choose(q,initial,ref).tolist() == [0]
    q[:,0] = .03*np.sin(np.arange(13)*np.pi/3)[:,None]
    before = q.copy()
    assert choose.choose(q,initial,ref).tolist() == [0]
    assert choose.choose_second(q,initial,ref).tolist() == [0]
    assert (choose.risk(q,initial,ref,second=True) < choose.risk(q,initial,ref)).all()
    np.testing.assert_array_equal(q,before)


def test_future_motion_changes_optimal_probe():
    q = np.zeros((1,6,13,7))
    q[0,1,:,0] = .03*np.sin(np.arange(13)*np.pi/3)
    q[0,2,:,1] = q[0,1,:,0]
    initial = np.zeros((1,7))
    ref = np.zeros((120,13,7))
    ref[...,0] = .02*np.arange(13)
    assert choose.choose(q,initial,ref).item() == 1
    ref = ref[..., [1,0,2,3,4,5,6]]
    assert choose.choose(q,initial,ref).item() == 2


def test_invalid_inputs_and_no_future_evidence_at_first_choice():
    q, x, ref, theta = inputs()
    with pytest.raises(ValueError):
        choose.risk(q,x,ref,theta=theta)
    with pytest.raises(ValueError):
        choose.choose(q[:,:5],x,ref)
    with pytest.raises(ValueError):
        choose.choose(q,x,ref[:0])
    with pytest.raises(ValueError):
        choose.choose_second(q,x,ref,theta[:,0])
    theta[1,1,3] = -1.
    with pytest.raises(ValueError):
        choose.choose_second(q,x,ref,theta)
    x[0,1] = np.nan
    with pytest.raises(ValueError):
        choose.choose(q,x,ref)
