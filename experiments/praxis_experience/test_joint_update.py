"""Verify the causal edited-window posterior with an independent direct integral."""
import numpy as np
import pytest
from scipy.special import logsumexp, roots_legendre

import joint_prefix
import joint_update as update


def simulate(u,initial,c,b,g):
    """Scalar-time recurrence in desired joint coordinates."""
    error = initial-u[0]
    rho = np.exp(-1./(1.5*(1.+g)))
    path = []
    for i in range(len(c)):
        error = rho*error+(1.-rho)*(b+c[i]-1.5*g*(u[i+1]-u[i]))
        path.append(u[i+1]+error)
    return np.stack(path,axis=-1)


def example(n=3,k=12):
    rng = np.random.default_rng(8136)
    u = np.cumsum(rng.normal(0.,.012,(n,k+1,7)),axis=1)
    c = rng.uniform(-.011,.011,(n,k,7))
    y = np.empty_like(u)
    y[:,0] = u[:,0]+rng.normal(0.,.003,(n,7))
    for i in range(n):
        b = rng.uniform(-.012,.012,7)
        g = rng.uniform(-.4,.6,7)
        y[i,1:] = simulate(u[i],y[i,0],c[i],b,g).T
    y[:,1:] += rng.normal(0.,.002,y[:,1:].shape)
    return u,y,c


def direct(u,y,c,noise):
    """Numerically integrate both parameters, including exact point masses."""
    x,w = roots_legendre(101)
    logZ = np.empty((7,4))
    estimates = np.empty((7,4,2))
    for f in range(4):
        b,bw = (.012*x,w/2) if f in (1,3) else (np.zeros(1),np.ones(1))
        g,gw = (.1+.5*x,w/2) if f in (2,3) else (np.zeros(1),np.ones(1))
        for j in range(7):
            prediction = simulate(u[:,j],y[0,j],c[:,j],b[:,None],g[None,:])
            squared = np.square((prediction-y[1:,j])/noise).sum(-1)
            logmass = np.log(bw[:,None]*gw[None,:])-squared/2.
            logZ[j,f] = logsumexp(logmass)
            posterior = np.exp(logmass-logZ[j,f])
            estimates[j,f] = np.sum(posterior*b[:,None]),np.sum(posterior*g[None,:])
    logits = np.log([.12,.22,.22,.44])+logZ.sum(0)
    family = np.exp(logits-logsumexp(logits))
    return np.einsum("jfa,f->aj",estimates,family)


@pytest.mark.parametrize("k",[2,12])
def test_unedited_exact_identity(k):
    u,y,c = example(n=66,k=k)
    expected = joint_prefix.infer(u,y,noise=.002,nodes=321)
    got = update.infer(u,y,np.zeros_like(c))
    np.testing.assert_array_equal(got,expected)
    c[::2] = 0.
    mixed = update.infer(u,y,c)
    np.testing.assert_array_equal(mixed[::2],expected[::2])


@pytest.mark.parametrize("k",[2,12])
def test_edited_window_direct_integral_and_convergence(k):
    u,y,c = example(n=1,k=k)
    got = update.infer(u,y,c)
    exact = direct(u[0],y[0],c[0],noise=.002)
    np.testing.assert_allclose(got[0],exact,rtol=0.,atol=2e-11)
    refined = update.infer(u,y,c,nodes=641)
    np.testing.assert_allclose(got,refined,rtol=0.,atol=2e-11)
    assert np.max(np.abs(got-update.infer(u,y,-c))) > .001


def test_one_edit_is_a_decaying_input_even_at_zero_damping_shift():
    c = np.zeros((12,7))
    c[2,3] = .017
    u = np.zeros((13,7))
    path = simulate(u,np.zeros(7),c,np.zeros(7),np.zeros(7))
    template = np.zeros_like(path)
    rho = np.exp(-1./1.5)
    template[3,2:] = .017*(1.-rho)*rho**np.arange(10)
    np.testing.assert_allclose(path,template,atol=1e-16)
    y = np.vstack((np.zeros(7),path.T))
    expected = direct(u,y,c,.002)
    got = update.infer(u[None],y[None],c[None])[0]
    np.testing.assert_allclose(got,expected,atol=2e-11,rtol=0.)
    assert np.max(np.abs(got-update.infer(u[None],y[None],np.roll(c,1,axis=0)[None])[0])) > 1e-4


def test_repeated_native_calls_keep_row_alignment_and_cache(monkeypatch):
    u,y,c = example(7)
    original = [v.copy() for v in (u,y,c)]
    update._quadrature.cache_clear()
    update._operators.cache_clear()
    count = []
    original_rule = np.polynomial.legendre.leggauss
    def counted(n):
        count.append(n)
        return original_rule(n)
    monkeypatch.setattr(np.polynomial.legendre,"leggauss",counted)
    full = update.infer(u,y,c)
    for k in (2,12):
        for i in range(7):
            single = update.infer(u[i:i+1,:k+1],y[i:i+1,:k+1],c[i:i+1,:k])
            if k == 12:
                np.testing.assert_allclose(single[0],full[i],rtol=0.,atol=2e-13)
    assert count == [321]
    for got,want in zip((u,y,c),original,strict=True):
        np.testing.assert_array_equal(got,want)


def test_fixed_version_and_numeric_reference():
    assert update.VERSION == "joint-update-v1"
    assert update.NOISE == .002 and update.NODES == 321
    rng = np.random.default_rng(515)
    q = rng.normal(0,.015,(512,13,7))
    y = q+rng.normal(0,.005,q.shape)
    c = rng.normal(0,.004,(512,12,7))
    want = [[.0016091553894900905,.0009254144371463177,.0013529454008111136,
             .00004391373592517081,-.0021041649613962794,-.0022379373124478863,.0032732322698882676],
            [.038524182986902515,.17751944863047936,.08671719112807313,-.030966567293345224,
             .06460354141667894,.06221492017198178,.16695564071941688]]
    np.testing.assert_allclose(update.infer(q[:1],y[:1],c[:1])[0],want,atol=2e-11,rtol=0.)


@pytest.mark.parametrize("kwargs",[dict(nodes=15),dict(nodes=32.5),dict(noise=0.),dict(noise=np.nan),
                                   dict(noise=-1),dict(noise=[.002]),dict(noise=True)])
def test_invalid_options(kwargs):
    with pytest.raises(ValueError):
        update.infer(*example(),**kwargs)


def test_no_implicit_broadcasting_or_partial_windows():
    q,y,c = example()
    for arrays in ((q[:0],y[:0],c[:0]),(q,y[:1],c),(q,y,c[:,:11]),(q,y,c[0]),
                   (q[:,:4],y[:,:4],c[:,:3]),(q[0],y[0],c[0]),(q,y,np.full_like(c,np.nan)),
                   (q.astype(complex),y,c),(q,np.full_like(y,np.inf),c)):
        with pytest.raises(ValueError):
            update.infer(*arrays)
