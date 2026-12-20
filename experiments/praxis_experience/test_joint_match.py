"""Check the pairing objective, sensor timing and recurrent evidence calculation."""
import numpy as np
import torch
import pytest
import joint_corpus as corpus
import joint_model as jm
import joint_match as mt


def toy():
    rng=np.random.default_rng(2130)
    x=rng.normal(0.,.01,(40,4,13,7)).cumsum(2)
    y=x+rng.normal(0.,.012,x.shape)
    p=corpus.draw(rng,40*4*3).reshape(40,4,3,2,7)
    return x,y,p


@pytest.mark.parametrize("k",[2,12])
def test_frozen_law(k):
    u,y,p=toy()
    u,y,p=[torch.as_tensor(v.reshape(-1,*v.shape[-2:])[:13]) for v in (u,y,p)]
    phi=mt.features(u[:,:k+1],y[:,:k+1],p).reshape(len(u),7,k,-1)
    pred=jm.forecast(u,y[:,0],p)
    residual=(y[:,1:k+1]-pred[:,:k])
    assert torch.allclose(phi[:,:,:,6].transpose(1,2)*.003,residual,atol=1.e-12)
    assert torch.allclose(phi[:,:,:,7].transpose(1,2)*.003,residual.abs(),atol=1.e-12)


@pytest.mark.parametrize("k",[2,12])
def test_paired_labels(k):
    u,y,p=toy()
    u[:,:,0,0]=np.arange(len(u))[:,None]
    p[:,:,:,0,0]=np.arange(len(u))[:,None,None]
    u[:,:,0,1]=np.arange(4)
    tasks=(np.arange(4)[None,:]+np.arange(len(u))[:,None])%6
    u[:,:,0,1]=tasks
    p[:,:,:,0,1]=tasks[:,:,None]
    x,z,w,target=mt.sample(jm.batch_data((u,y,p,tasks),"cpu"),2048,k,torch.Generator().manual_seed(20))
    assert torch.equal(x[:,0,0]==w[:,0,0],target.bool())
    assert (x[:,0,1]!=w[:,0,1]).all() and .43<float(target.mean())<.57
    assert x.shape==z.shape==(2048,k+1,7)


def test_permutation_and_inference():
    u,y,p=toy()
    net=mt.Matcher().eval()
    u,y,w=u[:,0,:3],y[:,0,:3],p[:,1]
    x=mt.log_ratio([net],u,y,w)
    assert x.shape==(40,3)
    np.testing.assert_allclose(x[:,[1,0,2]],mt.log_ratio([net],u,y,w[:,[1,0,2]]),atol=1.e-6)
    with pytest.raises(ValueError):
        mt.log_ratio([net],u[:,:2],y[:,:2],w)
    with pytest.raises(ValueError):
        mt.log_ratio([net],u,y,w*np.nan)
