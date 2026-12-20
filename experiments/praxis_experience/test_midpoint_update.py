"""Test decision boundaries, the reference RLS calculation and goal scoring."""
import numpy as np
import pytest

import midpoint_update as update
import midpoint_data as data
import midpoint_score as score


def rows(n=5):
    rng = np.random.default_rng(6)
    sensors = rng.normal(size=(n,10,8))
    sensors[:,:,2] = .22
    sensors[:,:,:2] = [.49,.01]
    sensors[:,:,3:7] = [1.,0.,0.,0.]
    sensors[:,:,7] = .6
    cmd = np.zeros((n,21,13),np.float32)
    cmd[:,:,:3] = [.49,.01,.22]
    cmd[:,:,5] = .1
    cmd[:,:,11] = 1.
    cmd[:,:,12] = .6
    view = rng.normal(size=(n,3,2,3,8))
    view[...,0] = 1.
    view[...,1:3] += [200.,115.]
    return sensors,cmd,view,view.copy()


def test_future_can_only_enter_as_command_or_forecast():
    args = rows()
    x = data.preview(*args)
    g = update.geometry(x,update.earlier(x),True)
    args[1][:,9:,:3] += .01
    other = data.preview(*args)
    for k in x:
        np.testing.assert_array_equal(x[k],other[k])
    x["seen"][:,2] += 100.
    x["past"][:,-1] += 150.
    x["dream"][:] += 82.
    x["hand"][:,9] += 20.
    changed = update.geometry(x,update.earlier(x),True)
    for k in g:
        np.testing.assert_array_equal(g[k],changed[k])
    with pytest.raises(ValueError):
        update.geometry({**x,"physical":np.zeros(3)},update.earlier(x))
    with pytest.raises(ValueError):
        update.geometry(x,{**update.earlier(x),"truth":np.zeros(1)})


def test_no_competing_action_leakage():
    args = rows()
    x = data.preview(*args)
    q = data.actions(args[1],"large")
    original = update.geometry(x,q)
    q["tip"][:,1:] += 100.
    q["grip"][:,1:] = 0.
    after = update.geometry(x,q)
    for key in original:
        np.testing.assert_array_equal(original[key][:,0],after[key][:,0])
    with pytest.raises(ValueError):
        data.actions(args[1],"mismatch")


def test_recursive_update_agrees_with_discounted_batch_solution():
    rng = np.random.default_rng(8340)
    design = rng.normal(size=(21,3,8))
    obs = rng.normal(size=(21,3,2))
    valid = rng.random((21,3))<.85
    before = update.fresh((3,))
    mem = before
    lam = .79
    for i in range(21):
        mem = update.rls(mem,design[i],obs[i],valid[i],lam)
        for j in range(3):
            take = np.where(valid[:i+1,j])[0]
            x,y = design[take,j],obs[take,j]
            n = len(take)
            weights = lam**np.arange(n-1,-1,-1)/update.SIGMA**2
            a = np.einsum("t,ti,tj->ij",weights,x,x)+np.eye(8)*(lam**n/update.ALPHA)
            b = np.einsum("t,ti,tj->ij",weights,x,y)
            np.testing.assert_allclose(mem[0][j],np.linalg.solve(a,b),atol=1.e-10)
            np.testing.assert_allclose(mem[1][j],np.linalg.inv(a),atol=1.e-10)
    np.testing.assert_array_equal(before[0],0.)
    with pytest.raises(ValueError):
        update.rls(before,design[0],obs[0],valid[0],0.)


def test_episode_boundaries_and_no_future_access():
    x = np.ones((4,3,8))
    delta = np.ones((4,3,2))
    valid = np.ones((4,3),bool)
    ids = ["a","a","b","b"]
    a = update.update(x,delta,valid,ids)
    delta[1] += 3.
    b = update.update(x,delta,valid,ids)
    np.testing.assert_array_equal(a[[0,2,3]],b[[0,2,3]])
    np.testing.assert_array_equal(a[0],a[2])
    assert np.max(abs(a[1]-b[1]))>1.e-3
    d = dict(task=ids,scene=[1,1,1,1],call=[4,5,4,5],cell=[0]*4)
    assert len(update.episode_ids(d))==4
    with pytest.raises(ValueError):
        update.episode_ids(dict(d,call=[4,3,4,5]))
    with pytest.raises(ValueError):
        update.episode_ids(dict(d,cell=[0,1,0,0]))


def test_raw_and_error_inputs_have_matched_information():
    z = rows()
    x = data.preview(*z)
    early = np.ones((5,3,2))
    x["dream"][:,1,0,:2,1] += .23
    blocks,records = update.history(x,early)
    for a,b in (("visual","surprise"),("predicted","residual")):
        np.testing.assert_array_equal(blocks[a][...,:-2],blocks[b][...,:-2])
        np.testing.assert_allclose(blocks[a][...,-2:]+blocks[b][...,-2:],records["observation"])
    x["dream"][:,1,:,0,0] = 0.
    missing,mask = update.history(x,early)
    np.testing.assert_array_equal(mask["eligible"][:,0],False)
    np.testing.assert_array_equal(missing["surprise"][:,0,-2:],0.)
    np.testing.assert_array_equal(missing["observed"],blocks["observed"])


def test_objective_uses_observable_goal_only():
    candidates = np.zeros((2,4,3,2))
    goals = np.ones((2,2,3,2))
    goals[:,0] = 0.
    candidates[:,2:] = 1.
    p = score.select(candidates,goals)
    np.testing.assert_array_equal(p[:,0,0],1.)
    np.testing.assert_array_equal(p[:,2:,1],.5)
    np.testing.assert_array_equal(p.sum(1),1.)
    with pytest.raises(ValueError):
        score.select(candidates,np.zeros((2,2,3,3)))


@pytest.mark.parametrize("level,n,m",[("large",25,23),("small",23,25)])
def test_shift_can_change_choice_but_preserves_all_predicted_effects(level,n,m):
    rng = np.random.default_rng(30)
    def labels(k):
        y = rng.normal(size=(3,k,3,2))
        return dict(truth=y,mask=np.ones((3,3),bool),physical=np.pad(y,[(0,0)]*3+[(0,1)]))
    actual,teacher = labels(n),labels(m)
    costs = score.physical_cost(actual,teacher)
    perfect = score.evaluate(actual["truth"],actual,costs,level)
    bias = score.evaluate(actual["truth"]+2.,actual,costs,level)
    for name in ("effect","arm","grip","direction"):
        ix = score.OUTCOMES.index(name)
        np.testing.assert_allclose(perfect[:,ix],0.,atol=1.e-8)
        np.testing.assert_allclose(bias[:,ix],0.,atol=1.e-8)
    i = score.OUTCOMES.index("regret_mm")
    np.testing.assert_allclose(perfect[:,i],0.,atol=1.e-8)
    assert np.all(bias[:,i]>0.)
