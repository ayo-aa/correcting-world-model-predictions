"""Check the independent trajectory-level profile and its static control."""
import numpy as np
import pytest

import joint_identify as j


def traces(shape=(), seed=17):
    rng = np.random.default_rng(seed)
    q = rng.normal(0, .023, (*shape, 13, 7)).cumsum(-2)
    start = q[..., 0, :]+rng.normal(0., .002, (*shape, 7))
    t = np.stack([rng.uniform(-.012, .012, (*shape, 7)),
                  rng.uniform(-.40, .60, (*shape, 7))], -2)
    y = np.concatenate((start[..., None, :], j.predict(q, start, t)), -2)
    return q, y, t


def test_known_ramps_and_initial_transient():
    step = np.arange(1, 8)*.005
    cmd = np.arange(13)[:,None]*step
    theta = np.vstack([np.linspace(-.006,.006,7), np.linspace(-.4,.6,7)])
    first = np.arange(7)*.001
    equilibrium = theta[0]-theta[1]*1.5*step
    decay = np.exp(-np.arange(1,13)[:,None]/(1.5*(1.+theta[1])))
    expected = cmd[1:]+equilibrium+decay*(first-equilibrium)
    np.testing.assert_allclose(j.predict(cmd, first, theta), expected, atol=1e-14)
    np.testing.assert_array_equal(j.predict(cmd, cmd[0], np.zeros((2,7))), cmd[1:])


@pytest.mark.parametrize("shape", [(), (1,), (4,3), (15,23)])
def test_recover_noiseless_oracle_across_chunk_boundaries(shape):
    q, y, truth = traces(shape)
    saved = q.copy(), y.copy()
    theta = j.infer(q, y, noise=0.)
    assert theta.shape == (*shape, 2, 7)
    np.testing.assert_allclose(theta[..., 0, :], truth[..., 0, :], atol=5e-8)
    np.testing.assert_allclose(theta[..., 1, :], truth[..., 1, :], atol=1.2e-6)
    np.testing.assert_array_equal(q,saved[0])
    np.testing.assert_array_equal(y,saved[1])


def test_inference_profiles_whole_paths_against_dense_independent_search():
    cmd, obs, _ = traces(seed=999)
    obs[1:] += np.random.default_rng(77).normal(scale=.001, size=(12,7))
    estimate = j.infer(cmd, obs)
    # Generate candidate paths independently for bias 0 and 1. Profile the
    # shared coefficient using the exact uniform moments for each joint.
    for joint in (0, 3, 6):
        g = np.linspace(-.6, .85, 14501)
        r = np.exp(-1./(1.5*(1.+g)))
        e = obs[0, joint]-cmd[0,joint]
        residuals = []
        for k in range(1,13):
            e = r*e-(1-r)*g*1.5*(cmd[k,joint]-cmd[k-1,joint])
            residuals.append(obs[k,joint]-cmd[k,joint]-e)
        residual = np.stack(residuals)
        w = 1.-r[None,:]**np.arange(1,13)[:,None]
        b = ((w*residual).sum(0)/((w*w).sum(0)+.001**2*3/.012**2)).clip(-.025,.025)
        score = ((residual-w*b)**2).sum(0)/.001**2+3*(b/.012)**2+12*(g-.1)**2
        best = score.argmin()
        np.testing.assert_allclose(estimate[:,joint], [b[best], g[best]], atol=.000052)


def test_pooled_resets_shared_parameters_and_prior_applied_once():
    cmd, obs, truth = traces((2,3))
    starts = obs[..., 0, :]
    obs[...,1:,:] = j.predict(cmd, starts, truth[:, :1])
    obs[...,1:,:] += np.random.default_rng(85).normal(scale=.001, size=obs[...,1:,:].shape)
    pooled = j.infer_many(cmd, obs)
    assert pooled.shape == (2,2,7)
    np.testing.assert_allclose(pooled, j.infer_many(cmd[:,::-1],obs[:,::-1]), atol=1e-9)
    np.testing.assert_allclose(j.infer_many(cmd[:,:1],obs[:,:1]),j.infer(cmd[:,0],obs[:,0]))
    # Two exact replicas have twice the data weight for the same prior.
    copied = j.infer_many(np.repeat(cmd,2,axis=1), np.repeat(obs,2,axis=1))
    np.testing.assert_allclose(copied, j.infer_many(cmd,obs,noise=.001/np.sqrt(2.)), atol=1e-9)


def test_unexcited_joint_and_offset_control():
    cmd = np.zeros((13,7))
    estimate = j.infer(cmd, cmd)
    np.testing.assert_allclose(estimate[0], 0.)
    np.testing.assert_allclose(estimate[1], .1, atol=1e-12)
    truth = np.vstack([np.linspace(-.012, .012, 7), np.zeros(7)])
    start = np.arange(7)/1000
    obs = np.vstack([start, j.predict(cmd,start,truth)])
    obs[1] += .2
    np.testing.assert_allclose(j.infer_offset(cmd,obs), truth, atol=1e-15)
    np.testing.assert_allclose(j.infer_offset_many(cmd[None],obs[None]), truth, atol=1e-15)


def test_hard_bounds_and_independent_batch_axes():
    cmd, obs, _ = traces((4,))
    truth = np.zeros((4,2,7))
    truth[:2,0,:] = np.array([-.05,.05])[:,None]
    truth[2:,1,:] = np.array([-.75,1.])[:,None]
    obs[:,1:] = j.predict(cmd, obs[:,0], truth)
    result = j.infer(cmd, obs)
    assert np.all(np.abs(result[:,0])<=.025) and np.all((result[:,1]>=-.6)&(result[:,1]<=.85))
    np.testing.assert_allclose(result[:2,0],truth[:2,0].clip(-.025,.025))
    np.testing.assert_allclose(result[2:,1],truth[2:,1].clip(-.6,.85))
    np.testing.assert_allclose(result, np.stack([j.infer(q,y) for q,y in zip(cmd,obs,strict=True)]), atol=1e-9)


def test_input_validation():
    q,y,theta=traces()
    with pytest.raises(ValueError):
        j.infer(q[1:],y[1:])
    with pytest.raises(ValueError):
        j.infer_many(q,y)
    with pytest.raises(ValueError):
        j.infer_many(q[None][:0],y[None][:0])
    with pytest.raises(ValueError):
        j.infer(q, y, noise=-1)
    with pytest.raises(ValueError):
        j.predict(q,y[0],theta-2.)
    y[5,1]=np.nan
    with pytest.raises(ValueError):
        j.infer_offset(q,y)
