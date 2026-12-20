from types import SimpleNamespace
import numpy as np
import pytest
from joint_response import ZERO, inverse, controller, mechanics, pilot
from joint_probes import machines, joint_options


class DummyArm:
    def __init__(self):
        self.calls=[]
        self.act_ids=np.arange(7)
        self.qpos_adr=np.arange(7)
        self.model=SimpleNamespace(actuator_biasprm=np.tile([0.,-20.,-2.],(8,1)),
                                actuator_gainprm=np.tile([20.,0.,0.],(8,1)),
                                actuator_gaintype=np.zeros(8),actuator_biastype=np.ones(8),
                                actuator_ctrlrange=np.tile([-2.,2.],(8,1)))
        self.feedforward=True
        self.substeps=20
        self.kv_over_kp=np.full(7,.1)
        self.data=SimpleNamespace(qpos=np.zeros(8))

    def run_substeps(self,x,y):
        self.calls.append((x,y))
        self.data.qpos[:7]=y


def test_mixed_force_matches_nominal_for_desired_ramp():
    a=DummyArm()
    rng=np.random.default_rng(9)
    for theta in pilot():
        step=rng.uniform(-.04,.04,7)
        x=rng.uniform(-1.,1.,7)
        target=x+15*.1*step
        vel=step*15
        nominal=20.*(target-x)-2.*vel
        corrected=target+inverse(theta,step,a.kv_over_kp)
        with mechanics(a,theta):
            values=a.model.actuator_biasprm[:7]
            actual=20.*corrected+values[:,0]+values[:,1]*x+values[:,2]*vel
            np.testing.assert_allclose(nominal,actual,rtol=0.,atol=2.e-14)
        np.testing.assert_array_equal(a.model.actuator_biasprm,np.tile([0.,-20.,-2.],(8,1)))


def test_model_and_original_requests_restored_after_error():
    a=DummyArm()
    p=pilot()[-1]
    x,y=np.zeros(7),np.ones(7)*.01
    with pytest.raises(RuntimeError):
        with mechanics(a,p),controller(a,p) as records:
            a.run_substeps(x,y)
            assert len(records)==1
            np.testing.assert_array_equal(a.calls[0][0],inverse(p,y,a.kv_over_kp))
            raise RuntimeError("Interrupt calibration")
    np.testing.assert_array_equal(a.model.actuator_biasprm,np.tile([0.,-20.,-2.],(8,1)))
    np.testing.assert_array_equal(x,np.zeros(7))
    np.testing.assert_array_equal(y,np.ones(7)*.01)
    a.run_substeps(x,y)
    assert len(records)==1


def test_unchanged_request_has_no_rounding():
    a=DummyArm()
    x,y=np.arange(7)/17.,np.arange(7)/19.
    with controller(a) as data:
        a.run_substeps(x,y)
    np.testing.assert_array_equal(a.calls[0][0],x)
    np.testing.assert_array_equal(a.calls[0][1],y)
    assert not data[0][2].any()


def test_bad_bound_rejected():
    a=DummyArm()
    for bad in (np.ones((2,7)),np.full((2,7),np.inf),ZERO.T):
        with pytest.raises(ValueError):
            with mechanics(a,bad):
                pass
    with pytest.raises(ValueError):
        with controller(a,policy=lambda *args:np.ones(7)):
            a.run_substeps(np.zeros(7),np.ones(7))


def test_support_and_transfer_response_schedule():
    x,y,z=[machines(r) for r in ("fit","select","test")]
    np.testing.assert_array_equal(z,machines("practice"))
    assert len(set(map(tuple,np.concatenate((x[1:],y[1:],z[1:])).reshape(-1,14))))==104
    assert not z[0].any() and not z[1:7,1].any() and not z[7:13,0].any()
    assert z[13:].all()
    move=joint_options(np.zeros(7),np.full(7,-1.),np.ones(7))
    assert move.shape==(5,12,7)
    assert not move[0].any() and not move[1,:,4:].any() and not move[2,:,:4].any()
    assert np.max(np.abs(move))<=.03
