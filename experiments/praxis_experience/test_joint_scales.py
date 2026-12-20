"""Independent deterministic checks for the shared predictive-scale baseline."""
import json
import os
from pathlib import Path

import numpy as np
import pytest
from scipy.special import logsumexp

import joint_prefix as prefix
import joint_scales as scales


def examples(n=4,b=3,k=2):
    rng = np.random.default_rng(4710)
    q = np.cumsum(rng.normal(0.,.01,(n,k+1,7)),axis=1)
    y = q+rng.normal(0.,.004,q.shape)
    mem = rng.uniform(-.012,.012,(n,b,2,7))
    mem[:,:,1] = rng.uniform(-.4,.6,(n,b,7))
    return q,y,mem


def test_direct_mixture_over_scale_and_hypothesis():
    q,y,mem = examples()
    sigma = [.001,.003,.006]
    weights = np.array([[.1,.2,.7],[.3,.3,.4],[1.,0.,0.],[0.,.5,.5]])
    prior = np.array([[.25]*4,[.2,.2,.1,.5],[.1,.1,.8,0.],[0.,0.,0.,1.]])
    got = scales.recall(q,y,mem,prior=prior,scales=sigma,scale_prior=weights,nodes=41)
    # Integrate actual densities in ordinary precision on this short prefix.
    old, fresh, means = [], [], []
    for s in sigma:
        est, evidence = prefix.infer(q,y,noise=s,nodes=41,return_log=True)
        means.append(est)
        fresh.append(np.exp(evidence))
        old.append(np.exp(prefix.candidate_log_likelihood(q,y,mem,noise=s)))
    likelihood = np.einsum("ns,snb->nb",weights,old)
    new = weights*np.asarray(fresh).T
    mean = np.einsum("ns,snij->nij",new/new.sum(1,keepdims=True),means)
    p = prior*np.column_stack((likelihood,new.sum(1)))
    p /= p.sum(1,keepdims=True)
    np.testing.assert_allclose(got["log_memory"],np.log(likelihood),atol=1e-11,rtol=0.)
    np.testing.assert_allclose(got["log_new"],np.log(new.sum(1)),atol=1e-11,rtol=0.)
    np.testing.assert_allclose(got["probability"],p,atol=1e-12,rtol=0.)
    np.testing.assert_allclose(got["scale_probability"],new/new.sum(1,keepdims=True),atol=1e-12)
    for tag,v in (("coherent",mean),("sensor",means[0])):
        np.testing.assert_allclose(got["local_"+tag],v,atol=1e-13,rtol=0.)
        expected = (p[:,-1,None,None]*v+(p[:,:-1,None,None]*mem).sum(1))
        np.testing.assert_allclose(got["recall_"+tag],expected,atol=1e-12,rtol=0.)


@pytest.mark.parametrize("k,b",[(1,0),(2,1),(4,8),(12,19)])
def test_shapes_and_stability_for_variable_width_and_length(k,b):
    q,y,mem = examples(3,b,k)
    result = scales.recall(q,y,mem,nodes=17)
    assert result["probability"].shape == (3,b+1)
    assert result["log_memory"].shape == (3,b)
    assert result["scale_probability"].shape == (3,len(scales.SCALES))
    assert all(np.isfinite(z).all() for z in result.values())
    np.testing.assert_allclose(result["probability"].sum(1),1.,atol=1e-13)
    if not b:
        np.testing.assert_array_equal(result["local_sensor"],result["recall_sensor"])
        np.testing.assert_array_equal(result["local_coherent"],result["recall_coherent"])


def test_repeated_queries_independent_of_adjacent_banks_and_slot_order():
    q,y,mem = examples()
    q[1],y[1] = q[0],y[0]
    originals = [v.copy() for v in (q,y,mem)]
    p = np.array([.02,.13,.25,.6])
    opts = dict(nodes=19,scales=(.002,.003))
    got = scales.recall(q,y,mem,prior=p,**opts)
    assert not np.array_equal(got["log_memory"][0],got["log_memory"][1])
    for i in range(len(q)):
        single = scales.recall(q[i:i+1],y[i:i+1],mem[i:i+1],prior=p,**opts)
        for key in got:
            np.testing.assert_allclose(got[key][i],single[key][0],atol=1e-12,rtol=0.)
    moved = scales.recall(q,y,mem[:,::-1],prior=p[[2,1,0,3]],**opts)
    np.testing.assert_allclose(got["probability"],moved["probability"][:,[2,1,0,3]],atol=1e-13)
    np.testing.assert_allclose(got["recall_sensor"],moved["recall_sensor"],atol=1e-13)
    np.testing.assert_allclose(got["recall_coherent"],moved["recall_coherent"],atol=1e-13)
    for a,b in zip(originals,(q,y,mem),strict=True):
        np.testing.assert_array_equal(a,b)


def test_posterior_priors_zero_exclusion_and_large_log_densities():
    a = np.full((3,3),-1e6)
    b = np.full(3,-1e6)
    np.testing.assert_allclose(scales.posterior(a,b,recurrence=[0.,.75,1.]),
                               [[0,0,0,1],[.25]*4,[1/3,1/3,1/3,0]],atol=1e-12)
    p = scales.posterior(a,b,prior=[1/16]*3+[13/16])
    np.testing.assert_allclose(p[1],[1/16]*3+[13/16],atol=1e-10)
    a[:,2] = 1.e6
    np.testing.assert_array_equal(scales.posterior(a,b,prior=[0.,0.,0.,1.]),
                                  np.tile([0.,0.,0.,1.],(3,1)))


def test_one_scale_returns_single_gaussian_with_identical_local_conventions():
    q,y,mem = examples(k=6)
    result = scales.recall(q,y,mem,scales=[.001],nodes=41)
    old = prefix.candidate_log_likelihood(q,y,mem,noise=.001)
    local,fresh = prefix.infer(q,y,noise=.001,nodes=41,return_log=True)
    logits = np.column_stack((old-np.log(3),fresh))
    np.testing.assert_allclose(result["probability"],np.exp(logits-logsumexp(logits,1,keepdims=True)),
                               rtol=0.,atol=1e-12)
    np.testing.assert_allclose(result["local_sensor"],local,rtol=0.,atol=1e-13)
    np.testing.assert_allclose(result["recall_sensor"],result["recall_coherent"],rtol=0.,atol=1e-13)


@pytest.mark.parametrize("kw",[
    dict(scales=[]),dict(scales=[0.,.01]),dict(scales=[np.inf]),dict(scales=.001),
    dict(scale_prior=[1.]),dict(scale_prior=[.3,.8],scales=[.001,.002]),
    dict(prior=[.5,.5]),dict(prior=[0.]*4),dict(prior=[.1,-.1,.5,.5]),
    dict(recurrence=[0.,.5]),dict(recurrence=1.1),dict(recurrence=np.nan),
    dict(nodes=8),dict(nodes=17.5)])
def test_invalid_settings(kw):
    with pytest.raises(ValueError):
        scales.recall(*examples(),**dict({"nodes":17},**kw))


def test_invalid_data():
    q,y,mem = examples()
    for bad in [(q[:0],y[:0],mem[:0]),(q,y[:,1:],mem),(q,y,mem[:,:,:,1:]),(q,y,mem[0]),
                (q.astype(complex),y,mem),(q,np.full_like(y,np.nan),mem)]:
        with pytest.raises(ValueError):
            scales.recall(*bad)
    mem[0,1,1,4] = -1.
    with pytest.raises(ValueError):
        scales.recall(q,y,mem)


def test_optional_opened_panel_reproduction():
    if not os.environ.get("JOINT_SCALES_T"):
        pytest.skip("Set JOINT_SCALES_T after the exploratory run.")
    from joint_model import sha
    folder = Path(os.environ["JOINT_SCALES_T"])/"joint-scales-v1"
    report = json.loads((folder/"complete.json").read_text())
    assert report["programs"]["joint_scales.py"] == sha(Path(scales.__file__))
    assert report["predictions"] == sha(folder/"predictions.npz")
    assert report["results"]["select"]["shared"]["nll"] == pytest.approx(.116922478147558,abs=1e-10)
    test = report["results"]["test"]
    assert test["shared"]["correct"] == 1192 and test["original"]["correct"] == 1137
    assert test["shared"]["false_accepts"] == 58 and test["original"]["false_accepts"] == 61
    assert test["shared"]["extreme_false_accepts"] == 0 and test["original"]["extreme_false_accepts"] == 25
    assert test["shared"]["nll"] == pytest.approx(.207388744033803,abs=1e-10)
    for label,expected in (("return",[1.35266336675112,1.34992114443080]),
                           ("novel",[2.77829884182404,2.67400541767371])):
        m = test["forecasts"][label]["means_mrad"]
        np.testing.assert_allclose([m["recall_sensor"],m["recall_coherent"]],expected,atol=1e-10,rtol=0.)
    with np.load(folder/"predictions.npz",allow_pickle=False) as data:
        assert data["probability"].shape == (2592,9)
        np.testing.assert_allclose(scales.posterior(data["log_memory"],data["log_new"]),
                                   data["probability"],atol=1e-13,rtol=0.)
