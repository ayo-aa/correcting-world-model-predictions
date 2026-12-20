"""Independent checks for the geometry, sampling and feedback experiment."""
import os
from pathlib import Path
import numpy as np
import pytest

from practice_choose import acquire, benefit, learn, split, SELECTION
from practice_effect import difference, encode, measure, solve, VIEWS
from practice_observations import gather, separate


def synthetic(n=25):
    rng = np.random.default_rng(123)
    hand = np.zeros((n,8))
    hand[:,:3]=(.49,0.,.38)
    hand[:,4]=1.
    hand[:,7]=.6
    cmd = np.zeros((n,9,15,13))
    cmd[...,:3]=hand[:,None,None,:3]+rng.normal(size=(n,9,15,3))*.01
    cmd[...,[3,7,11]]=np.array([1.,-1.,-1.])
    cmd[...,12]=rng.uniform(size=cmd[...,12].shape)
    now = np.ones((n,2,2,3,8))
    now[...,1:3]=(222.,105.)
    now[...,4:6]=4.5
    video = np.repeat(now[:,None],3,axis=1)
    video[...,1:3]+=rng.normal(size=video[...,1:3].shape)
    camera = np.repeat(video[:,None],9,axis=1)
    camera[...,1:3]+=rng.normal(size=camera[...,1:3].shape)
    return dict(hand=hand,now=now,video=video,commands=cmd),dict(camera=camera)


def test_full_conditional_covariance():
    a = np.random.default_rng(31).standard_normal((2,5,6,4))
    for noise in (.3,1.,2.7):
        score,var = benefit(a,noise)
        for k,s in enumerate(a):
            x = s.reshape(-1,4)
            cov = np.einsum("ai,bi->ab",x,x)
            for i in range(5):
                ids = np.arange(30)//6==i
                own = cov[ids][:,ids]
                cross = cov[ids][:,~ids]
                gain = np.linalg.solve(own+noise**2*np.eye(6),cross)
                np.testing.assert_allclose(score[k,i],(gain*cross).sum()/4.,rtol=1.e-11)
                np.testing.assert_allclose(var[k,i],own.trace())
    # A movement with unique variation has no value for any other action.
    x = np.array([[[[2.,0.]],[[0.,1.]],[[0.,1.]]]])
    score,var=benefit(x)
    assert var.argmax()==0 and score[0,0]==0. and score[0,1]>0.


def test_effect_symmetry_and_inputs():
    x,y = synthetic()
    rows=np.arange(25)
    a,b=rows*0,rows%8+1
    for view in VIEWS:
        design = encode(x,0,view)["x"]
        z = difference(design,rows,a,b)
        np.testing.assert_array_equal(z,-difference(design,rows,b,a))
        np.testing.assert_array_equal(difference(design,rows,a,a),0.)
        q = x["commands"].copy()
        q[:,3:,:,:3] += .02
        changed = encode(dict(x,commands=q),0,view)["x"]
        np.testing.assert_array_equal(design[:,:3],changed[:,:3])
        future = x["video"]+3.
        alt = encode(dict(x,video=future),0,view)["x"]
        assert np.array_equal(alt,design)==(view=="hand")
    with pytest.raises(ValueError):
        encode(dict(x,success=np.ones(25)),0,"hand")
    with pytest.raises(ValueError):
        measure(x,y,rows,a,a,0)
    with pytest.raises(ValueError):
        measure(x,y,rows,a,b+9,0)


def test_reads_chosen_observations_only():
    x,y=synthetic()
    a,b,choice=split(25,531,12)
    design=encode(x,0,"video")
    corrupt=np.full_like(y["camera"],np.nan)
    corrupt[a,0]=y["camera"][a,0]
    corrupt[a,choice]=y["camera"][a,choice]
    for method in ("change","endpoints"):
        first,m=learn(x,y,design,0,a,b,choice,method)
        second,m2=learn(x,{"camera":corrupt},design,0,a,b,choice,method)
        np.testing.assert_array_equal(first,second)
        assert m==m2 and m["interactions"]==24
    with pytest.raises(ValueError):
        learn(x,{"camera":corrupt},design,0,a,b,choice,"routine")
    with pytest.raises(ValueError):
        learn(x,y,design,0,a,a,choice,"separate")


def test_selection_uses_only_previous_measurements():
    x,y=synthetic()
    a,b,random=split(25,388,12)
    z=encode(x,0,"video")
    for method in SELECTION:
        chosen,value=acquire(x,y,z,0,a,random,51,method,block=4)
        np.testing.assert_array_equal(chosen[:4],random[:4])
        denied=np.full_like(y["camera"],np.nan)
        if method in ("uncertainty","transfer"):
            denied[a[:8],0]=y["camera"][a[:8],0]
            denied[a[:8],chosen[:8]]=y["camera"][a[:8],chosen[:8]]
        again,score=acquire(x,{"camera":denied},z,0,a,random,51,method,block=4)
        np.testing.assert_array_equal(again,chosen)
        np.testing.assert_array_equal(score,value)
    with pytest.raises(ValueError):
        split(24,531,13)


def test_known_response():
    q=np.random.default_rng(33)
    x=q.standard_normal((19,3,3,2,4))
    w=np.arange(4)*.2
    y=np.einsum("...d,d->...",x,w)
    ok=np.ones(y.shape[:-1],bool)
    np.testing.assert_allclose(solve(x,y,ok,penalty=1.e-6),w,atol=1.e-7)
    with pytest.raises(ValueError):
        solve(x,y,~ok)


def test_local_training_forks():
    root=Path(os.getenv("PRAXIS_RECORDINGS","."))
    if not list((root/"practice").glob("*.npz")):
        pytest.skip("Requires the original training data")
    d,m=gather(root,False)
    inputs,obs,index=separate(d)
    assert m["repeated_states"]==9*m["decisions"]
    assert not ({"task","scene","call","actual","sensor"}&set(inputs))
    assert set(obs)=={"camera"}
    assert (index["scene"]>=2100).all() and (index["scene"]<=2131).all()
