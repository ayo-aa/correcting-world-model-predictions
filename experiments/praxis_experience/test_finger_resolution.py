"""Verify the decomposition with events visible only at the physics rate."""
import numpy as np
import pytest
from types import SimpleNamespace
from finger_resolution import N,H,analyze
from finger_account import account


def fixture():
    z=np.zeros((4,6,2,H*N+1),dtype=np.uint8)
    u=np.zeros((4,6,2,H,3))
    u[...,0]=np.linspace(1,12,12)
    y=np.zeros(z.shape+(3,))
    tip=np.zeros_like(y)
    tip[...,0]=.001*np.arange(1+N*H)/N
    return u,y,tip,z


def test_brief_and_absent_during_same_command():
    u,y,tip,z=fixture()
    z[0,:,1,10:14]=3
    z[1,:,1,10:14]=1
    z[2,:,1,N]=3
    y[:,:,1,11:,2]=.002
    k=analyze(u,y,tip,z)
    types=k["types"]
    np.testing.assert_array_equal(types["visible"][:,0],[0,0,1,0])
    np.testing.assert_array_equal(types["new"][:,0],[1,0,0,0])
    np.testing.assert_array_equal(types["brief"][:,0],[1,1,0,0])
    np.testing.assert_array_equal(types["pads_identical"][:,0],[0,0,0,1])
    np.testing.assert_allclose(k["contribution"]["visible"][:,0],[0.,0.,2.,0.])
    np.testing.assert_allclose(k["contribution"]["brief"][:,0],[2.,2.,0.,0.])
    np.testing.assert_allclose(k["contribution"]["uncovered"][:,0],[0.,0.,0.,2.])
    np.testing.assert_allclose(k["errors"]["still"],2.)
    np.testing.assert_array_equal(k["est"]["command15"][0],0.)
    np.testing.assert_allclose(k["est"]["command510"][0,:,0],4/N)
    np.testing.assert_allclose(k["est"]["observed510"][0,:,0],4/N)


def test_exact_following_and_reversal():
    u,y,tip,z=fixture()
    z[:,:,1,1:]=3
    y[:,:,1,1:]=tip[:,:,1,1:]-.5*tip[:,:,1,1:2]
    k=analyze(u,y,tip,z)
    np.testing.assert_allclose(k["errors"]["observed510"],0.,atol=1.e-9)
    np.testing.assert_allclose(k["errors"]["command510"],0.,atol=1.e-9)
    assert (k["errors"]["observed15"]>.45).all()
    inv=analyze(u,y[:,:,::-1],tip[:,:,::-1],z[:,:,::-1])
    for v in k["errors"]:
        np.testing.assert_allclose(k["errors"][v],inv["errors"][v])
    u[0,0,1,3,0]+=1.
    with pytest.raises(AssertionError):
        analyze(u,y,tip,z)


def test_additive_explanation_and_signed_cancellation():
    held=np.zeros((1,23,H+1),np.uint8)
    held[:,13:19,1:3]=3
    command=np.zeros((1,23,H,3))
    command[...,0]=np.arange(1,H+1)
    movement=np.zeros((1,23,H+1,3))
    movement[:,13:19,1:,0]=[.5,1.5,2.,.75]+[.75]*8
    x=SimpleNamespace(paths={"request":command})
    y=SimpleNamespace(pads=held,movement=movement)
    results=account(x,y)
    np.testing.assert_allclose(results["command"],2.)
    np.testing.assert_allclose(results["absent"],-1.25)
    np.testing.assert_allclose(results["magnitude"],.75)
    np.testing.assert_allclose(results["coupling_error"],1.25)
    assert results["middle"].all()
    assert not results["end"].any()
