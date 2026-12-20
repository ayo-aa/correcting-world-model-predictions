"""Physical consistency, acquisition and held-out measurement invariants."""
import numpy as np
import pytest
from tray_physics import (Worlds, FIRST, PROBES, V0, REFERENCE, SPEEDS, EVALUATE, EVALUATE_SPEED,
                          BRAKES, DELIVER, generate, goals, observations, reference_library,
                          integrate_test, TOLERANCE)
from tray_memory import Library, information, metrics, deliver
from tray_study import physical, prediction_loss, permuted, paired


def test_static_limit_and_rollout_integration():
    w=Worlds(np.ones(1),np.array([4.]),np.array([3.]),np.zeros(1))
    _,d=w.outcome(np.array([3.,4.,4.01]),.5)
    assert d[0,0]==d[0,1]==0. and d[0,2]>0.
    with pytest.raises(ValueError):w.outcome(np.array([0.]),.6)
    with pytest.raises(ValueError):w.outcome(np.array([2.]),0.)
    r=integrate_test()
    assert r["maximum_error_mm"]<.001 and 0<r["slipping"]<r["trials"]


def test_independent_sensors_goals_and_actions():
    assert not set(EVALUATE)&set(PROBES)
    assert not set(BRAKES)&set(REFERENCE)
    assert not set(DELIVER)&set(PROBES)
    assert EVALUATE_SPEED not in SPEEDS
    a,b=goals("development");x,y=goals("development")
    np.testing.assert_array_equal(a,x);np.testing.assert_array_equal(b,y)
    assert not np.allclose(a,goals("test")[0][:len(a)])


def test_information_error_identity():
    x=np.arange(4)[:,None]
    y=np.array([[0.,0.],[0.,0.],[0.,0.],[2.,4.]])
    assert information(x,y)[1]==pytest.approx(1.)
    assert information(np.zeros_like(x),y)[1]==pytest.approx(0.)
    assert information(x,np.ones_like(y))[0]==0.


def test_inaccessible_probe_response_does_not_matter():
    memory=Library(*reference_library())
    rows=observations("development")[:64]
    selected=memory.hypotheses(rows[:,FIRST])["predictive"]
    original=memory.responses(rows,FIRST,selected)
    changed=np.full_like(rows,90)
    changed[:,FIRST]=rows[:,FIRST]
    changed[np.arange(len(rows)),selected]=rows[np.arange(len(rows)),selected]
    again=memory.responses(changed,FIRST,selected)
    for old,new in zip(original,again):
        assert old is new
    target=goals("development")[1][:len(rows)]
    np.testing.assert_array_equal(memory.plan(original,target),memory.plan(again,target))
    x,_=physical(rows,selected,target)
    y,_=physical(changed,selected,target)
    np.testing.assert_array_equal(x,y)
    negative=permuted(rows,selected)
    np.testing.assert_array_equal(negative[:,FIRST],rows[:,FIRST])


def test_pairwise_difference_formula_and_perfect_memory():
    library=Library(*reference_library())
    assert abs(library.power-2.)<1.e-10
    readings=observations("development")[:16]
    belief=library.responses(readings,FIRST,8)
    true=[x[:16] for x in generate("development").outcome(EVALUATE,EVALUATE_SPEED)]
    measured=metrics(belief,true)
    yhat=np.stack([h.slide for h in belief])
    pred=(np.stack([h.stop for h in belief]),yhat,np.stack([h.stable for h in belief]))
    direct=prediction_loss(pred,true)
    for key in direct:
        np.testing.assert_allclose(measured[key],direct[key])
    i,j=np.triu_indices(yhat.shape[1],1)
    expected=np.abs((yhat[:,i]-yhat[:,j])-(true[1][:,i]-true[1][:,j])).mean(1)
    np.testing.assert_allclose(expected,measured["contrast_mae"])
    target=np.array([25.,41.,55.])
    d=np.full((10,len(DELIVER)),45.)
    _,speed=deliver(d,target,library.power)
    np.testing.assert_allclose(45.*(speed/V0)**2,target,atol=TOLERANCE)
    assert paired(np.ones(20),np.ones(20))["ci"]==[0.,0.]
