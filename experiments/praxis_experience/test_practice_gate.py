"""Check the frozen motor observer, tree evaluation and information available before probing."""
import os
import numpy as np
import pytest
import practice_gate as gate


def test_alternative_noise_is_shared():
    y=np.zeros((63,3,13,7))
    for role in gate.SEEDS:
        z=gate.measured(y,role,(0,1,2))
        np.testing.assert_array_equal(z[:,:1],gate.measured(y[:,:1],role,(0,)))
        np.testing.assert_array_equal(z[:,1:],gate.measured(y[:,1:],role,(1,2)))
        np.testing.assert_array_equal(z[:,1],z[:,2])
        assert not z[:,:,0].any() and np.any(z[:,0]!=z[:,1])


def test_combination_uses_separate_coefficients():
    a=np.full((8,2,7),-.001)
    b=np.full_like(a,.002)
    p=gate.combine(a,b,[1.,0.])
    np.testing.assert_array_equal(p[:,0],b[:,0])
    np.testing.assert_array_equal(p[:,1],a[:,1])
    with pytest.raises(ValueError):
        gate.combine(a,b,[0.,1.1])


def test_tree_direction_and_unavailable_information():
    rng=np.random.default_rng(92)
    a=rng.normal(size=(2000,3))
    truth=(a[:,0]>0).astype(float)
    b=rng.normal(size=(500,3))
    model=gate.fit_tree(a,truth,b)
    score=gate.decision_function(model,b)
    assert np.mean((score>.5)==(b[:,0]>0))>.98
    with pytest.raises(ValueError):
        gate.decision_function(model,np.hstack([b,b]))


def test_global_minimum_and_future_window():
    x=np.linspace(0.,.27,13)[None,None,:,None]*np.ones((5,2,13,7))
    a=np.zeros((5,2,7))
    b=np.ones_like(a)
    b[:,0]*=.01
    b[:,1]*=.3
    z=x[:,:,0]
    post=gate.predict(x,z,b[:,None])
    y=np.concatenate((z[:,:,None],post),axis=2)
    np.testing.assert_array_equal(gate.forecast_error(b,x,y),np.zeros((5,2)))
    assert gate.calibrate(a,b,x,y)["weights"]==[1.,1.]


def test_saved_policy_reacts_only_to_responses():
    if not os.environ.get("PRAXIS_PRACTICE_BASE"):
        pytest.skip("Supply the frozen acquisition fit")
    from pathlib import Path
    import json
    t=Path(os.environ["PRAXIS_PRACTICE_BASE"])
    p=t/"fit-practice-v2"
    policy=json.loads((p/"policy.json").read_text())
    u,y,_=gate.read(t,"validation",[0])
    y=gate.measured(y,"validation",(0,))[:,0]
    enc=gate.load_observer(t)
    _,feat,d=gate.observation(enc,u[:,0],y)
    score,trigger=gate.predict_choice(policy,feat,d)
    with np.load(p/"validation.npz") as f:
        np.testing.assert_allclose(score,f["scores"],rtol=0,atol=1.e-12)
        np.testing.assert_array_equal(trigger,f["trigger"])
    z=y.copy()
    z[:,1:]=u[:,0,1:]
    _,changed,new=gate.observation(enc,u[:,0],z)
    alt,_=gate.predict_choice(policy,changed,new)
    np.testing.assert_array_equal(alt[:,1],score[:,1])
    assert not np.allclose(alt[:,0],score[:,0])
    with pytest.raises(ValueError):
        gate.observation(enc,u[:,0,:12],z[:,:12])
