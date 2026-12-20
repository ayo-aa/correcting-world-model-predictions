import numpy as np
import pytest
import torch

from joint_identify import predict
from joint_model import Observer,forecast,train_pair,validation_pairs
from joint_rollout import local
from lock_joint import assignments


def test_closed_form_forecast_matches_independent_integrator():
    rng=np.random.default_rng(171)
    theta=rng.uniform(-.4,.6,size=(29,2,7))
    theta[:,0]*=.015
    command=rng.normal(0,.035,size=(29,13,7))
    initial=command[:,0]+rng.normal(0,.001,(29,7))
    expected=predict(command,initial,theta)
    param=torch.tensor(theta,requires_grad=True)
    y=forecast(torch.tensor(command),torch.tensor(initial),param)
    np.testing.assert_allclose(y.detach().numpy(),expected,atol=1.e-12,rtol=1.e-12)
    y.square().sum().backward()
    assert torch.isfinite(param.grad).all() and (param.grad.abs().sum((0,2))>0).all()


@pytest.mark.parametrize("kind,parameters",[("gru",4482),("mlp",4412)])
def test_observer_bounded_and_per_joint(kind,parameters):
    net=Observer(kind).eval()
    u=torch.randn(8,13,7)*.02
    y=u+.004
    theta=net(u,y)
    assert theta.shape==(8,2,7) and sum(t.numel() for t in net.parameters())==parameters
    assert (theta[:,0].abs()<=.025).all() and (theta[:,1].min()>=-.6) and theta[:,1].max()<=.85
    y[:,:,5]=0.
    alt=net(u,y)
    assert torch.equal(theta[:,:,:5],alt[:,:,:5])


def test_training_pair_changes_task_and_fixes_the_response():
    torch.manual_seed(80)
    x=torch.arange(120,dtype=torch.float32)[:,None,None,None].expand(-1,6,13,7)
    y=torch.arange(65,dtype=torch.float32)[None,:,None,None,None].expand(120,-1,6,13,7)
    u,first,future,last=train_pair((x,y),180)
    assert (torch.floor(u[:,0,0]/20)!=torch.floor(future[:,0,0]/20)).all()
    assert torch.equal(first[:,0],last[:,0])
    assert not torch.equal(first[:,1:],last[:,1:])
    a,b,c,d=validation_pairs(x[:16].numpy(),y[:16,:17].numpy())
    assert np.all(a[:,0,0]!=c[:,0,0]) and np.array_equal(b[:,0],d[:,0])


def test_balanced_support_assignment():
    a=assignments()
    assert a.shape==(54,25)
    np.testing.assert_array_equal(np.sort(a[:,1:],axis=1),np.tile(np.arange(24),(54,1)))
    assert (np.sum(a>=12,axis=0)==27).all()
    assert (np.sum(a.reshape(9,6,25)>=12,axis=1)==3).all()


def test_local_fit_activates_only_after_observations():
    u=np.arange(91).reshape(13,7)*.0002
    y=u+.0003
    w=np.vstack((np.ones(7)*.006,np.zeros(7)))
    policy=local(w,u,y)
    for i in range(12):
        np.testing.assert_array_equal(policy(u[i],u[i+1],y[i],np.ones(7)),np.zeros(7))
    np.testing.assert_array_equal(policy(u[12],u[12],y[12],np.ones(7)),-w[0])
    policy=local(w,u,y)
    with pytest.raises(AssertionError):
        policy(u[0],u[1],y[0]+.001,np.ones(7))
