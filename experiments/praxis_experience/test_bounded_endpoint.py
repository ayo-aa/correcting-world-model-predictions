"""Independent endpoint tests with synthetic trajectories and events only."""
import os
from types import SimpleNamespace

import numpy as np
import pytest

import bounded_endpoint as ep
from response_design import GROUPS


def test_blind_balanced_selection():
    goal = ep.design.design()["goal"]
    selected = ep.selection(goal)
    assert selected.shape==(108,2,3)
    np.testing.assert_array_equal(selected,ep.selection(goal.copy()))
    assert selected[0].tolist()==[[0,251,0],[0,14,8]]
    np.testing.assert_array_equal(goal[selected[:,:,1],selected[:,:,2]],selected[:,:,0])
    assert np.bincount(selected[:,:,2].ravel()).tolist()==[18]*6+[14,13,27,27,27]
    for i in range(108):
        assert (selected[i,:,0]==i).all() and selected[i,0,1]!=selected[i,1,1]
    for c in range(11):
        cases = ep.cases(np.int64(c))
        assert all(type(h) is int for _,_,h in cases)
        assert len(cases)==4 and {h for _,_,h in cases[:2]}=={0,1}
        if c<8:
            assert cases[0]==("matched","learned",c%2)
            assert cases[1]==("replaced","learned",1-c%2)


@pytest.mark.parametrize("first,gap,expected",[
    (36,None,(True,True,True,False,38)),
    (36,39,(True,True,False,False,38)),
    (36,53,(True,False,False,False,38)),
    (37,None,(False,False,False,True,-1)),
    (52,None,(False,False,False,False,-1))])
def test_boundary(first,gap,expected):
    e = ep.Events(3)
    for t in range(1,54):
        e.step(t>=first and t!=gap,False,False)
    assert e.summary(38)==expected


def test_wrong_before_and_after_success():
    e = ep.Events(1)
    e.step(True,True,False)
    assert e.wrong and e.hit==-1
    e = ep.Events(1)
    e.step(True,False,False)
    e.step(False,True,False)
    assert not e.wrong and e.hit==1


@pytest.mark.parametrize("name",GROUPS["bowl"]+GROUPS["stack"])
def test_synthetic_physics(name):
    """Replay generated motions with the native gate and the independent auditor."""
    if "PRAXIS_SIM_CACHE" not in os.environ:
        pytest.skip("Provide local simulator assets to run this synthetic check.")
    from praxis_sim import assets
    from praxis_sim.env import SimEnv,EnvConfig
    from praxis_sim.robot import pos_rot_to_pose12,site_to_policy
    from collect_response import snapshot
    from joint_gate import branch
    from bounded_replay import Edit
    cache = os.environ["PRAXIS_SIM_CACHE"]
    assets.ensure_assets(cache,download=False)
    spec = EnvConfig(render=False)
    spec.scene.assets_dir = cache
    spec.task.name = name
    scene = 7357362
    rng = np.random.default_rng(144)
    with SimEnv(spec) as env:
        env.reset(scene)
        pos,rot = site_to_policy(*env.arm.site_pose(),env.arm.frame)
        u = np.array([np.r_[pos_rot_to_pose12(pos+[t*.0004,0.,0.],rot),.2] for t in range(39)])
        q,v = [env.data.qpos.copy()],[env.data.qvel.copy()]
        for t,cmd in enumerate(u):
            if t==ep.SHIFT:
                record = snapshot(env)
            env.step(cmd[:12],cmd[12])
            q.append(env.data.qpos.copy())
            v.append(env.data.qvel.copy())
        q,v = np.array(q),np.array(v)
        zero = np.zeros((2,7))
        truth = rng.uniform([[-.01],[-.35]],[[.01],[.55]],(2,7))
        noise = rng.normal(0.,.001,(13,7))
        noise[0] = 0.
        nom,(pinch,objs),summary = ep.execute(env,scene,u,zero,zero,noise,False,q,v)
        ref = np.zeros((len(q),7))
        ref[22:,4:7] = pinch
        base = SimpleNamespace(record=record,u=u,bodies=[env.model.body(x.name).id for x in env.task.objects()],
                               ref=(ref,np.concatenate([np.zeros((22,*objs.shape[1:])),objs])))
        policy = Edit("learned",truth,noise)
        metrics,trace = branch(env,base,truth,policy=policy)
        log,_,_ = ep.execute(env,scene,u,truth,truth,noise,True,q,v,(pinch,objs))
        np.testing.assert_array_equal(log["q"],nom["q"])
        np.testing.assert_array_equal(log["edits"][21:len(u)],trace[:,2])
        assert not log["edits"][:23].any() and log["edits"][23].any() and log["refit"]==33
        assert len(log["conditions"])==len(u)+16
        params = np.stack((truth,policy.theta))
        z = log["sensor"][21:34]
        ep.compare(log,metrics,params,trace[:12,4],nom["q"][21:34],z,True)
        altered = metrics.copy()
        altered[1] = 1.-altered[1]
        with pytest.raises(AssertionError):
            ep.compare(log,altered,params,trace[:12,4],nom["q"][21:34],z,True)
