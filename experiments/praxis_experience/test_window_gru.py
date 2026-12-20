import numpy as np
import torch
from fit_window import batches, fit, indices, update_data
from window_gru import commands, encode, WindowGRU, SEEDS, averages, objective, END, surface_mask
from types import SimpleNamespace
from response_design import GROUPS


def data(n=2):
    rng=np.random.default_rng(66029)
    x={k:rng.standard_normal((n,*shape)).astype("f4")*.03 for k,shape in (
        ("past",(6,13)),("requested",(12,13)),("prior_hand",(7,11)),("prior_obj",(7,3,3)),("size",(3,3)))}
    x["mask"]=np.tile([1,0,1],(n,1)).astype(bool)
    return x


def test_exact_arm_and_finger_queues():
    x=data()
    a=commands(x["past"],x["requested"])
    u=np.concatenate([x["past"],x["requested"]],axis=1)
    for d in range(5):
        for c in range(5):
            np.testing.assert_array_equal(a[:,d,c,:,:12],u[:,6-d:18-d,:12])
            np.testing.assert_array_equal(a[:,d,c,:,12],u[:,6-c:18-c,12])


def test_equal_commands_and_missing_objects():
    x=data()
    x["past"][:,:,12]=x["requested"][:,:,12]=.4
    f,closest=encode(**x)
    assert not (closest==1).any()
    x["prior_obj"][:,:,1]=0.
    x["size"][:,1]=9.
    z,nearest=encode(**x)
    np.testing.assert_array_equal(f,z)
    np.testing.assert_array_equal(closest,nearest)
    model=WindowGRU().eval()
    val,forecast=model(torch.from_numpy(f))
    assert forecast.shape==(2,5,5,36,8)
    assert val.abs().max()<1.e-6
    np.testing.assert_allclose(f[:,:,0],f[:,:,4])
    assert sum(p.numel() for p in model.parameters())==13097


def test_restricted_cells_and_centering():
    y=np.zeros((4,5,5,3),bool)
    f=np.zeros((4,5,5,3,36,8),"f4")
    for i,j in np.argwhere(surface_mask(True)==0):
        y[:,i,1,j]=1
        f[:,i,1,j]=100
    rel,target=averages(y,f,True)
    assert not rel.any() and not target.any()
    rel,target=averages(y,f)
    assert np.any(rel) and np.any(target)
    np.testing.assert_allclose(rel.sum(2),0.,atol=1.e-6)
    np.testing.assert_allclose(target[1,1,1],100.,rtol=1.e-6)


def test_gradient_control_and_invalid_future():
    z=torch.from_numpy(encode(**data())[0])
    a=torch.rand(2,5,5,END,8)
    y=torch.rand(2,5,5)
    v=torch.ones(2,END)
    v[:,24:]=0
    mask=torch.ones(5)
    for mode in (True,False):
        net=WindowGRU()
        q=net(z,mode)
        loss,_=objective(q,y,a,v,mask)
        a2=a.clone()
        a2[...,24:,:]=888.
        loss2,_=objective(q,y,a2,v,mask)
        torch.testing.assert_close(loss,loss2,atol=0.,rtol=0.)
        loss.backward()
        assert (net.local.weight.grad is not None)==mode
        assert (net.next.weight.grad is not None)==mode
        assert net.ranker[0].weight.grad.norm()>0 and net.memory.weight_ih_l0.grad.norm()>0


def test_validation_is_separate_and_batches_are_paired():
    a=SimpleNamespace(roles=np.array(["fit"]*120+["select"]*16),
        tasks=np.array([t for t in GROUPS["train"] for _ in range(20)]+["cube_in_tray"]*16))
    groups,val=indices(a)
    b=batches(groups,1729,30)
    np.testing.assert_array_equal(b,batches(groups,1729,30))
    assert not np.isin(b,val).any() and np.all(np.ptp(b.reshape(30,6,4)//20,axis=2)==0)
    assert all(len(np.unique(r))==24 for r in b)
