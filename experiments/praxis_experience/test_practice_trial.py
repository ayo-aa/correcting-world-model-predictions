"""Check the transfer comparison before looking at additional task outcomes."""
import numpy as np

from practice_effect import encode,VIEWS
from practice_trial import query,pair_delta,score,fit_one,forecasts,contrasts,SEEDS
from test_practice_effect import synthetic


def test_agreement_and_sign():
    a=np.zeros((6,3,3,2))
    a[:,:,:,0]=1.
    active=np.ones(a.shape[:-1],bool)
    include=np.ones((3,3),bool)
    for s in (0,1,-1):
        z=score(a*s,a,active,include)
        np.testing.assert_allclose(z["gain"],s/np.pi)
        np.testing.assert_allclose(z["agreement"],.5+.5*s)
        np.testing.assert_allclose(z["squared"],(s-1)**2)
        np.testing.assert_allclose(z["active_error"],np.abs(s-1))


def test_query_images():
    x,y=synthetic(7)
    arm=np.pad(x["commands"][:,:5],((0,0),(0,0),(0,3),(0,0)))
    raw={"palm":x["hand"].repeat(5,axis=0),"commands":arm.reshape(-1,18,13)}
    now=np.repeat(x["now"][:,None,:,0],5,axis=1)
    video=np.repeat(x["video"][:,None,:,:,0],5,axis=1)
    video[:,[1,3],:,:,:,1]+=3.
    q=query(raw,now,video)
    np.testing.assert_array_equal(q["commands"][:7],arm[:,[0,2],:15])
    np.testing.assert_array_equal(q["commands"][7:],arm[:,[1,3],:15])
    np.testing.assert_array_equal(q["video"][:7,:,:,0],video[:,0])
    np.testing.assert_array_equal(q["video"][7:,:,:,0],video[:,1])
    np.testing.assert_array_equal(pair_delta(video),0.)
    design={v:encode(x,0,v) for v in VIEWS}
    fit=fit_one(x,y,design,0,SEEDS[0],(3,),1)
    predictors={v:encode(q,0,v) for v in VIEWS}
    truth=np.zeros((14,3,3,2))
    active=np.zeros(truth.shape[:-1],bool)
    include=np.ones((7,3),bool)
    r=forecasts(predictors,{k:np.stack([a]) for k,a in fit.items()},truth,active,include,3)
    m=contrasts(r,{v:"fixed-plus" for v in VIEWS})
    assert all(np.isfinite(f).all() for z in m.values() for f in z.values())
    np.testing.assert_array_equal(m["video-transfer"]["gain"],0.)
    np.testing.assert_array_equal(m["video-transfer"]["squared"],m["video-videoselected"]["squared"])
