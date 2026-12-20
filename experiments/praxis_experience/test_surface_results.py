"""Numerical checks on the probability mixture and layout weights."""
import numpy as np
import torch
from surface_results import mix_errors, transfer, stats


def test_norm_of_each_prediction_precedes_averaging():
    rng=np.random.default_rng(42)
    baseline=rng.normal(size=(1087,3))
    change=rng.normal(size=(1087,3))
    p=np.array([[0.,.2,.8],[.2,1.,.5]])
    w=rng.random(len(baseline))
    w/=w.sum()
    actual=mix_errors(baseline,change,w,p)
    point=np.linalg.norm(baseline+(p[:,:,None,None]-.5)*change,axis=-1)
    np.testing.assert_allclose(actual,np.stack([point@w,(point**2)@w],axis=-1),atol=1e-12)


def test_informed_wrong_and_uninformed_posteriors():
    # Uneven windows per layout, uneven layouts per task and an ignored object.
    a={"scene":np.array([1,1,2,3]),"task":np.array(["A","A","A","B"]),
       "mask":np.array([[1,0],[1,0],[1,0],[1,1]],dtype=bool)}
    y=torch.zeros(4,2,2,12,2,3)
    y[:,:,1,:,:,0]=torch.tensor([1.,1.,5.,9.])[:,None,None,None]/50.
    y[:3,:,1,:,1,0]=100.
    p=np.array([[[[0.,0.],[1.,1.]],[[1.,1.],[0.,0.]]]])
    weights={"correct":np.array([[1.,0.]]),"random":np.array([[.5,.5]])}
    t=transfer(a,y,y,p,weights)
    expected=stats(a,torch.zeros_like(y),y)[:,0].mean()
    np.testing.assert_allclose(expected,6.)
    for key,value in {"prior":3.,"label":0.,"wrong":6.,"matched/correct":0.,
                      "swapped/correct":6.,"matched/random":3.}.items():
        np.testing.assert_allclose(t[key]["path_mm"],value,atol=1.e-6)
    np.testing.assert_allclose(t["matched/random"]["path_mse"],2*t["prior"]["path_mse"])
