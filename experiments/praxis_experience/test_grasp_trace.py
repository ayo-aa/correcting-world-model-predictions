"""Confirm dense recorded measurements and an independently corrupted endpoint."""
import json
import numpy as np
import pytest

from grasp_trace import record
from partial_execution import bodies,history
from spectrum_capture import MODES,capture
from test_partial_execution import setup


@pytest.mark.parametrize("task",["stack_three_blocks","peg_in_hole_6mm"])
def test_trace_and_failure(task):
    from praxis_sim.env import SimEnv
    from praxis_sim.scripted import ScriptedPick
    from praxis_sim.pose import wire_to_arrays
    with SimEnv(setup(task)) as env:
        obs=env.reset(2100)
        names,ids,_=bodies(env)
        policy=ScriptedPick()
        policy.reset(env)
        u=np.column_stack(wire_to_arrays(policy.step(obs)))[:21]
        q,v,pos=[],[],[]
        for step in range(22):
            if step:
                env.step(u[step-1,:12],float(u[step-1,12]))
            q.append(env.data.qpos.copy())
            v.append(env.data.qvel.copy())
            pos.append(env.data.xpos[ids])
        info=dict(scene=2100,passed=True,task=task,names=names,ticks=21,maximum_error=0.,
                  digest="source",success=env.summary()["success"],split="train")
        tape=dict(pose=u[:,:12],grip=u[:,12],qpos=np.stack(q),qvel=np.stack(v),object_xyz=np.stack(pos),
                  prompt=env.prompt,start=np.array([0]),length=np.array([21]),original_sha="source",
                  info=json.dumps(info))
        _,original=history(env,tape,info)
        earlier=dict(scene=2100,objects=names,**{k:np.stack([r[k] for r in original]) for k in original[0]})
        def dummy(env,renderer):
            return env.data.qpos[:2].copy()
        r=capture(env,None,earlier,tape,task,dummy,np.stack)
        trial=dict(**r,task=task,objects=names,modes=MODES,scene=2100)
        out=record(env,tape,trial)
        assert out["hand"].shape==(1,len(MODES),12,8)
        np.testing.assert_array_equal(out["hand"][:,:,-1],r["sensor"][:,1:])
        np.testing.assert_array_equal(out["position"][:,:,0],np.broadcast_to(r["actual"][:,:1],r["actual"][:,1:].shape))
        np.testing.assert_array_equal(out["contact"][:,0],earlier["contacts"][:,0])
        damaged=trial["sensor"].copy()
        damaged[0,5,7]+=.001
        with pytest.raises(AssertionError):
            record(env,tape,dict(trial,sensor=damaged))
        with pytest.raises(ValueError):
            record(env,dict(tape,info=json.dumps(dict(info,split="eval"))),trial)
