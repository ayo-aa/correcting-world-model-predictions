"""Confirm dense recorded measurements and a corrupted intermediate contact."""
import json
import numpy as np
import pytest

from finger_physics import record,N,ACTIONS
from partial_execution import bodies,history
from unittest.mock import patch
import partial_execution
import gentle_motion
from test_partial_execution import setup


@pytest.mark.parametrize("task",["stack_three_blocks","peg_in_hole_6mm"])
def test_substeps_exact_and_corrupted(task):
    from praxis_sim.env import SimEnv
    from praxis_sim.scripted import ScriptedPick
    from praxis_sim.pose import wire_to_arrays
    with SimEnv(setup(task)) as env:
        obs=env.reset(2201)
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
        info=dict(scene=2201,passed=True,task=task,names=names,ticks=21,maximum_error=0.,
                  digest="source",success=env.summary()["success"],split="eval")
        tape=dict(pose=u[:,:12],grip=u[:,12],qpos=np.stack(q),qvel=np.stack(v),object_xyz=np.stack(pos),
                  prompt=env.prompt,start=np.array([0]),length=np.array([21]),original_sha="source",
                  info=json.dumps(info))
        with patch.object(partial_execution,"GRID",gentle_motion.GRID),\
                patch.object(partial_execution,"schedule_after",gentle_motion.schedule):
            _,original=history(env,tape,info)
        trial=dict(scene=2201,objects=names,task=task,verified=True,
                   **{k:np.stack([r[k] for r in original]) for k in original[0]})
        out=record(env,tape,trial)
        assert out["pinch"].shape==(1,12,409,3)
        np.testing.assert_array_equal(out["contact"][:,:,::N],trial["contacts"][:,ACTIONS])
        np.testing.assert_array_equal(out["position"][:,:,::N],trial["positions"][:,ACTIONS])
        damaged=trial["contacts"].copy()
        damaged[0,7,3,0]^=1
        with pytest.raises(AssertionError):
            record(env,tape,dict(trial,contacts=damaged))
        with pytest.raises(ValueError):
            record(env,dict(tape,info=json.dumps(dict(info,split="train"))),trial)
