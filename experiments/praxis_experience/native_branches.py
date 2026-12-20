"""Collect four frozen Praxis proposals at one pre-contact pose in push and lift.

Each sample starts a new policy session. The movement is a single native chunk.
Both the task-specific scripted continuation and the unassisted endpoint are saved.
These are development measurements. They are not Runway benchmark scores.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import numpy as np

from nndl_research.environments.transfer import TransferEnv, OutcomeRules

SEEDS = (8000,8024,8001,8025,8002,8026,8003,8027, *range(8004,8024),*range(8028,8032))
DRAWS = (0,17,41,89)


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def execute(env,commands):
    xyz,hand,contact,projected=[],[],[],[]
    first=env.observe()
    xyz.append(first["target_xyz"])
    hand.append(np.r_[first["ee_pose"],first["grip"]])
    projected.append(first["target_xy_px"])
    for pose,grip in zip(*commands,strict=True):
        obs=env.step(pose,float(grip))
        xyz.append(obs["target_xyz"])
        hand.append(np.r_[obs["ee_pose"],obs["grip"]])
        contact.append(obs["contact"])
        projected.append(obs["target_xy_px"])
    native=env.xyz().copy()
    native_touched=bool(any(row[5] for row in env.physics_trace))
    native_success=bool(env.blocks.status.success) if env.task=="lift" else bool(
        np.linalg.norm(native[:2]-env.goal)<=env.rules.goal_radius and not env.audit["off_table"])
    finish=env.finish()
    return dict(positions=np.stack(xyz),observed_hand=np.stack(hand),contact=np.array(contact),
        target_pixel=np.stack(projected),native=native,final=env.xyz().copy(),success=bool(finish["success"]),
        native_touched=native_touched,native_success=native_success,
        fixture=bool(env.audit["fixture_contact"]),off_table=bool(env.audit["off_table"]),
        ik=int(env.arm.ik_misses-env._initial["ik_misses"]),elapsed=env.tick)


def one_scene(policy,cfg,task,seed,destination):
    import torch
    from praxis import single_arm
    from nndl_research.collection import PraxisTile
    from record_praxis_research import step_with_features
    t0=time.monotonic()
    rules=OutcomeRules(goal_radius=.012)
    env=TransferEnv(task,seed,render=True,scene_scheme="source-v1",rules=rules)
    try:
        physical=TransferEnv(task,seed,render=False,scene_scheme="source-v1",rules=rules)
        try:
            env.restore()
            physical.restore()
            start=env.observe()
            s0=digest(env.snapshot()["state"])
            if s0!=digest(physical.snapshot()["state"]):
                raise ValueError("Renderer and dynamics branches disagree")
            history={"image.exterior":start["exterior"][None],"image.wrist":start["wrist"][None],
                "robot_state.ee_pose":np.asarray([start["ee_pose"]],np.float32),
                "grip":np.asarray([[start["grip"]]],np.float32),"descriptor":"praxis.sim"}
            class Query:
                @staticmethod
                def obs_dict():
                    return history
            rows=[]
            for draw in DRAWS:
                sampler_seed=1000*seed+draw
                session=policy.pipe.session(prompt=env.prompt,seed=sampler_seed,
                   max_context_chunks=cfg.session.max_context_chunks,control_mode=cfg.session.control_mode,
                   exec_horizon=None)
                h,width=policy.canvas_hw
                tol=session.state.aspect_tol
                tile=PraxisTile(h,width//2,single_arm.ASPECT_TOL if tol is None else tol,session.state.antialias)
                result,features=step_with_features(session,Query,cfg.sampler.num_steps)
                frames=session.decode_video(result).permute(0,2,3,1).contiguous().cpu().numpy()
                commands=single_arm.wire_to_arrays(result.commands)
                if (int(result.seed)!=sampler_seed or len(commands[0])!=21 or len(frames)!=21
                    or any(not np.isfinite(x).all() for x in commands)):
                    raise RuntimeError("Invalid first-call output")
                physical.restore()
                if s0!=digest(physical.snapshot()["state"]):
                    raise ValueError("Different initial state across draws")
                values=execute(physical,commands)
                physical.restore()
                repeated=execute(physical,commands)
                for key,arr in values.items():
                    np.testing.assert_array_equal(arr,repeated[key])
                rows.append(dict(values,draw=draw,sampler_seed=sampler_seed,frames=frames,
                    commands=np.column_stack(commands),taps=features))
                del session,result
            if len({digest(r["commands"]) for r in rows})!=len(rows):
                print("Repeated proposals retained",task,seed,flush=True)
            common=dict(task=task,scene=seed,layout_group="dev" if seed<8024 else "validation",
                frame="pre-command with post-command physical state retained",initial_sha=s0,
                prompt=env.prompt,job=os.getenv("SLURM_JOB_ID"),native_horizon=21,physics_replayed=True,
                push_tolerance_m=rules.goal_radius,gpu=torch.cuda.get_device_name(),
                native_task="push endpoint or lift before the fixed 15-command vertical continuation",
                time_s=time.monotonic()-t0,peak_memory=int(torch.cuda.max_memory_allocated()))
            with destination.with_suffix(".partial").open("wb") as stream:
                np.savez_compressed(stream,metadata=json.dumps(common,allow_nan=False),target=env.goal,
                     start_exterior=start["exterior"],start_wrist=start["wrist"],camera=start["projection"],
                     raw_to_tile=tile.transform(start["exterior"].shape[:2]),
                     **{key:np.stack([row[key] for row in rows]) for key in rows[0]})
            destination.with_suffix(".partial").replace(destination)
            print("Verified",task,seed,"successes",sum(row["success"] for row in rows),
                  "seconds",round(common["time_s"],2),flush=True)
        finally:
            physical.close()
    finally:
        env.close()


def main():
    from praxis.sim.loop import ModelPolicy,check_model_paths,select_egl_device
    from praxis_sim.config import load_config
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--set",action="append",default=[])
    a=p.parse_args()
    cfg=load_config(a.config,[*a.set,"session.exec_horizon=null","policy.type=model","policy.decode_video=true",
           "model.action_cuda_graphs=false","viewer.enabled=false","output.video=false","sampler.cfg_scale=1.0"])
    check_model_paths(cfg)
    select_egl_device(cfg.render.egl_device)
    a.output.mkdir(parents=True,exist_ok=True)
    import torch
    if torch.cuda.get_device_properties(0).total_memory<74*1024**3:
        raise RuntimeError("The one-device recorder requires an 80 GB GPU")
    if shutil.disk_usage(a.output).free<18*1024**3:
        raise RuntimeError("Insufficient storage for the branch recorder")
    policy=ModelPolicy.from_config(cfg,"")
    try:
        for seed in SEEDS:
            for task in ("push","lift"):
                dest=a.output/f"{task}-{seed}.npz"
                if dest.exists():
                    with np.load(dest,allow_pickle=False) as f:
                        assert json.loads(str(f["metadata"]))["physics_replayed"] and tuple(f["draw"])==DRAWS
                    continue
                if time.time()+150>=int(os.environ["SLURM_JOB_END_TIME"]) or shutil.disk_usage(a.output).free<12*1024**3:
                    print("Pausing at a completed group",flush=True)
                    return
                try:
                    one_scene(policy,cfg,task,seed,dest)
                except ValueError as error:
                    if "staged source frame" not in str(error):
                        raise
                    print("Visibility exclusion",task,seed,repr(error),flush=True)
    finally:
        policy.close()
    if not any(a.output.glob("*.npz")):
        raise ValueError("No eligible scenes were captured")


if __name__=="__main__":
    main()
