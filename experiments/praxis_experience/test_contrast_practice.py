"""Check practice schedules, the original replay, timing and branch identity."""
import numpy as np
import pytest

from contrast_practice import capture, schedule, MODES, STEPS
from test_partial_execution import setup
import praxis_factorial as split


def test_practice_simulation():
    from praxis_sim.env import SimEnv
    from praxis_sim.scripted import ScriptedPick
    from praxis_sim.pose import wire_to_arrays
    with SimEnv(setup("stack_three_blocks")) as env:
        obs = env.reset(2100)
        names = split.names_for(env)
        body = [env.model.body(z).id for z in names]
        model = ScriptedPick()
        model.reset(env)
        cmd = np.column_stack(wire_to_arrays(model.step(obs)))
        q, v, p = [], [], []
        for i in range(len(cmd)+1):
            if i:
                env.step(cmd[i-1, :12], float(cmd[i-1, 12]))
            q.append(env.data.qpos.copy())
            v.append(env.data.qvel.copy())
            p.append(env.data.xpos[body].copy())
        tape = dict(arm=cmd, pose=cmd[:, :12], grip=cmd[:, 12], prompt=env.prompt, qpos=np.stack(q),
                    qvel=np.stack(v), object_xyz=np.stack(p), start=[0], length=np.array([21]), original_sha="source")
        tape["seed"] = [3]
        def read(env, renderer):
            return np.r_[float(env.tick_count), env.data.qpos[:3]]
        z = capture(env, None, tape, 2100, "stack_three_blocks", names, read, np.stack)
        np.testing.assert_array_equal(z["camera"][0,:,:,0],np.broadcast_to(STEPS,(len(MODES),3)))
        np.testing.assert_array_equal(z["actual"][0,0],tape["object_xyz"][list(STEPS)])
        np.testing.assert_array_equal(z["camera"][0,0,:,1:],tape["qpos"][list(STEPS),:3])
        np.testing.assert_array_equal(z["commands"][0,0],cmd[:15])
        bad = tape["qpos"].copy()
        bad[1,0] += .01
        with pytest.raises(AssertionError):
            capture(env,None,dict(tape,qpos=bad),2100,"stack_three_blocks",names,read,np.stack)


def test_match_perturbations_and_guard():
    cmd = np.zeros((19,13), np.float32)
    cmd[:,0] = np.arange(19)*.01
    cmd[:,12] = .5
    task = "peg_in_hole_6mm"
    for k in range(5):
        m,plan = schedule(cmd, task, 2101,k)
        np.testing.assert_array_equal(m[0],cmd[:15])
        np.testing.assert_allclose(m[1,:,:3]+m[2,:,:3],m[0,:,:3]*2.,atol=1.e-6)
        np.testing.assert_array_equal(m[7,:,:3],m[1,:,:3])
        np.testing.assert_array_equal(m[7,:,12],m[6 if plan[3]>0 else 5,:,12])
        np.testing.assert_array_equal(m[3,-1],cmd[14+int(plan[1])])
        np.testing.assert_array_equal(m[4,-1],cmd[14-int(plan[1])])
        np.testing.assert_allclose(m[8,-1],m[1,-1],atol=1.e-7)
        np.testing.assert_allclose(np.linalg.norm(m[1,-1,:3]-m[0,-1,:3])*1000.,plan[0],atol=1.e-4)
        np.testing.assert_array_equal(m,schedule(cmd,task,2101,k)[0])
    for seed in (2000,2132,2207,4012):
        with pytest.raises(ValueError):
            schedule(cmd, task, seed, 0)
