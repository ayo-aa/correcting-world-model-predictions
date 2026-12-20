"""Fair choice of a single grip command under shared initial conditions."""
import numpy as np
import torch
import pytest
from contact_probe import ACTIONS, classification, gate, observations, policies
from contact_model import SurfaceMotion,SurfaceRecognition
from response_design import MAX_OBJECTS as K, HORIZON as H, HISTORY as N


def data():
    n=4
    hand=np.zeros((n,N+1,11))
    obj=np.zeros((n,N+1,K,3))
    req=np.zeros((n,ACTIONS,H,13))
    req[1:,:,:,12]=.6
    req[:,3,:,12]=.85
    obj[2,:,:,0]=.16
    return dict(scene=np.array([1,1,1,2]), tick=np.array([21,33,45,21]),
                prior_hand=hand, prior_obj=obj, mask=np.ones((n,K),bool),
                past=np.zeros((n,N,13)),size=np.full((n,K,3),.02),requested=req,
                hand=np.zeros((n,3,ACTIONS,H,11)),obj=np.zeros((n,3,ACTIONS,H,K,3)),
                touch=np.zeros((n,3,ACTIONS,H,K)),already=np.array([False,False,False,True]))


def test_no_consequences_or_later_evidence_reach_selector():
    raw=data()
    fits={("contrast",42):SurfaceMotion().eval()}
    with torch.no_grad():
        scenes,idx,before=policies(raw,fits)
        assert list(scenes)==[1,2] and list(idx)==[1,-1]
        assert before["geometry"][0,3]==1
        raw["hand"].fill(np.nan)
        raw["obj"].fill(np.nan)
        raw["requested"][2].fill(np.nan)
        raw["prior_hand"][2].fill(np.nan)
        _,_,after=policies(raw,fits)
    for name in before:
        np.testing.assert_array_equal(before[name],after[name])


def test_duplicate_decisions_rejected():
    a=data()
    a["tick"][0]=33
    with pytest.raises(AssertionError):
        gate(a)


def test_identical_probes_get_identical_sensor_noise_and_no_trigger_abstains():
    a=data()
    a["requested"][1]=a["requested"][1,0]
    fits={("recognition",73):SurfaceRecognition().eval()}
    q=observations(a,gate(a)[1],fits,draws=4)
    np.testing.assert_allclose(q[0,0],q[0,-1],atol=1e-6,rtol=0)
    np.testing.assert_array_equal(q[1],np.full_like(q[1],.5))


def test_uniform_mixture_scores_one_action_not_the_average_prediction():
    p=np.empty((1,ACTIONS,2,2))
    p[:,:3]=1
    p[:,3:]=0
    out,_=classification(p,np.full((1,ACTIONS),1./ACTIONS))
    np.testing.assert_allclose([out["brier"],out["accuracy"]],[.5,.5])
