"""Cross video and action noise at the same native, mid-episode Praxis call.

Four cells and an exact-seed repeat. The original, unmodified sample advances
the rendered episode. All candidates use an independently restored physics
branch. Videos are model outputs and no oracle video is supplied to the model.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from unittest.mock import patch
import numpy as np

CELLS=((0,0),(1,0),(0,1),(1,1),(0,0))
CALLS=(3,4)
INDICES=(0,3,6,9,12,15,18)
SEEDS=(4012,4013,4016)
VIDEO_INCREMENT=27
ACTION_INCREMENT=53


def task_order():
    from praxis_sim.eval_suites import DROID_TASKS,HARD_TASKS
    all_tasks=tuple(DROID_TASKS+HARD_TASKS)
    first=("peg_in_hole_6mm","stack_three_blocks","lift_cube","cube_on_plate",
           "move_block","block_in_bowl","press_button","pick_color_block")
    result=first+tuple(t for t in all_tasks if t not in first)
    assert len(set(result))==len(result)==18 and set(result)==set(all_tasks)
    return result


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def state(env):
    import mujoco
    spec=mujoco.mjtState.mjSTATE_INTEGRATION
    q=np.empty(mujoco.mj_stateSize(env.model,spec))
    mujoco.mj_getState(env.model,env.data,q,spec)
    return np.r_[q,env.arm.q_cmd,env.arm.grip_cmd,env.tick_count]


def names_for(env):
    if env.task.name=="press_button":return ["button"]
    return [o.name for o in env.task.objects()]


def wire(commands):
    from praxis import single_arm
    pos,grip=single_arm.wire_to_arrays(commands)
    out=np.column_stack((pos,grip))
    if out.shape!=(24,13) or not np.isfinite(out).all():
        raise ValueError(f"Invalid command chunk {out.shape}")
    return out


def replay(env,seed,prefix,initial,cmd):
    env.reset(seed)
    for row in prefix:
        env.step(row[:12],float(row[12]))
    np.testing.assert_array_equal(state(env),initial)
    names=names_for(env)
    assert names
    body=[env.model.body(name).id for name in names]
    def read():
        return (env.data.xpos[body].copy(),env.arm.pinch().copy(),env.arm.grip(),
           env.task.status.success,env.task.status.failed,env.arm.ik_misses,env.arm.bad_rows,
           env.task.depth(env.data) if env.task.name=="press_button" else 0.)
    data=[read()]
    for u in cmd:
        env.step(u[:12],float(u[12]))
        data.append(read())
    values={k:np.stack(v) for k,v in zip(
        ("positions","pinch","grip","success","failed","ik","bad_row","button_depth"),zip(*data))}
    if not all(np.isfinite(v).all() for v in values.values()):raise ValueError("Invalid physics")
    return values,state(env)


def checking(config,seed):
    """A headless, scripted control for the reset and task coverage only."""
    from praxis_sim.env import SimEnv
    from praxis_sim.scripted import ScriptedPick
    from praxis_sim.pose import wire_to_arrays
    for name in task_order():
        config.task.name=name
        cfg=config.env_config()
        cfg.render=False
        with SimEnv(cfg) as env,SimEnv(cfg) as branch:
            obs=env.reset(seed)
            policy=ScriptedPick()
            policy.reset(env)
            prefix=[]
            for i in range(5):
                commands=np.column_stack(wire_to_arrays(policy.step(obs)))
                initial=state(env)
                if i in CALLS:
                    result,last=replay(branch,seed,prefix,initial,commands)
                    assert len(result["positions"])==25
                for row in commands:
                    obs=env.step(row[:12],float(row[12]))
                    prefix.append(row)
                if i in CALLS:
                    np.testing.assert_array_equal(last,state(env))
            assert len(prefix)<=env.max_ticks
            print("Checked",name,seed,len(prefix),names_for(env),flush=True)


def noise_override(original,video_salt,action_salt,cell,draws):
    """Record the two CPU noise draws and alter only the selected seed."""
    def draw(shape,seed,salt):
        if salt==video_salt:
            key="video";offset=VIDEO_INCREMENT*cell[0]
        elif salt==action_salt:
            key="action";offset=ACTION_INCREMENT*cell[1]
        else:
            raise ValueError("Unexpected sampler noise salt")
        if key in draws:raise ValueError("Extra noise draw")
        noise=original(shape,int(seed)+offset,salt)
        draws[key]=(int(seed)+offset,digest(noise.detach().cpu().numpy()))
        return noise
    return draw


def check_draws(data,seed):
    assert len(data)==len(CELLS)
    for i,cell in enumerate(CELLS):
        for axis,key,inc in [(0,"video",VIDEO_INCREMENT),(1,"action",ACTION_INCREMENT)]:
            assert data[i][key][0]==seed+cell[axis]*inc
            for j,other in enumerate(CELLS):
                equality=data[i][key][1]==data[j][key][1]
                if equality!=(cell[axis]==other[axis]):
                    raise RuntimeError("Random draws differ from the factorial plan")


def sample(session,history):
    """Preserve the exact ChunkInputs from the ordinary session step.

    The stock step advances the chunk index exactly once. Additional draws call
    the same sampling function on the same prepared inputs. Decoding into the
    robot frame does not advance the session.
    """
    import torch
    from praxis import model
    from dataclasses import replace
    raw=model.seeded_normal
    inner=session._sample
    captures=[]
    def carry(inputs):
        captures.append(inputs)
        return inner(inputs)
    data=[];draws=[]
    with torch.inference_mode():
        for i,cell in enumerate(CELLS):
            log={}
            override=noise_override(raw,model.VIDEO_SALT,model.ACTION_SALT,cell,log)
            with patch.object(model,"seeded_normal",override):
                if i==0:
                    with patch.object(session,"_sample",carry):
                        first=session.step(history.obs_dict())
                    assert len(captures)==1
                    x=captures[0]
                    index=session.state.chunk_index
                    result=first
                else:
                    v,a,_=inner(x)
                    normalized,relative=session.state.decode_actions(x,a)
                    commands=session.state.rel_to_wire(relative,x.pose8_now)
                    result=replace(first,commands=commands,pred_video_latent=v,
                        pred_action_norm=a,action_rows_norm=normalized,action_rel=relative)
                    assert session.state.chunk_index==index
            draws.append(log)
            out=wire(result.commands)
            frames=session.decode_video(result).permute(0,2,3,1).contiguous().cpu().numpy()
            assert frames.shape==(len(out),224,832,3) and frames.dtype==np.uint8
            assert result.pred_video_latent is not None
            latent=result.pred_video_latent.detach().float().cpu().numpy().copy()
            if not np.isfinite(latent).all():raise ValueError("Nonfinite video latent")
            data.append((out.copy(),frames[list(INDICES)].copy(),latent,
                          np.array(result.action_rows_norm,copy=True)))
    check_draws(draws,int(first.seed))
    commands,video,latent,actions=map(np.stack,zip(*data))
    # Preserve numerical repeat differences. The scorer must compare the effect
    # to this same-seed variation before drawing a conclusion.
    return dict(commands=commands,imagined=video,actions_normalized=actions,
        video_seeds=[d["video"][0] for d in draws],action_seeds=[d["action"][0] for d in draws],
        video_noise=[d["video"][1] for d in draws],action_noise=[d["action"][1] for d in draws],
        sample_seed=int(first.seed),depth=int(first.depth),
        latent_distance=np.array([[np.sqrt(np.mean(np.square(a-b),dtype=float))
                                 for b in latent] for a in latent]),latent_hash=[digest(v) for v in latent])


def group(cfg,policy,seed,folder,end):
    from praxis_sim.env import SimEnv
    from praxis.sim.loop import FrameCheck,History
    from praxis import single_arm
    task=cfg.task.name
    head=cfg.env_config()
    head.render=True
    cpu=cfg.env_config()
    cpu.render=False
    with SimEnv(head) as env,SimEnv(cpu) as branch:
        obs=env.reset(seed)
        policy.prompt=env.prompt
        policy.reset(env,seed)
        session=policy.session
        history=History()
        frame_check=FrameCheck()
        history.push(obs);frame_check(obs)
        prefix=[]
        for i in range(max(CALLS)+1):
            if time.time()+100>=end:return False
            before=time.monotonic()
            if i in CALLS:
                filename=folder/f"{task}-{seed}-{i}.npz"
                start=state(env)
                saved=sample(session,history)
                values=[];ends=[]
                for cmd in saved["commands"]:
                    v,last=replay(branch,seed,prefix,start,cmd)
                    values.append(v);ends.append(last)
                assert digest(start)==digest(state(env))
                raw=saved["commands"][0]
                current=history.latest
                measured=[current]
                views=dict(exterior=current.exterior.copy(),wrist=current.wrist.copy(),
                     ee_pose=current.ee_pose.copy(),measured_grip=current.grip)
            else:
                result=session.step(history.obs_dict())
                raw=np.column_stack(single_arm.wire_to_arrays(result.commands))
                del result
            for row in raw:
                obs=env.step(row[:12],float(row[12]))
                history.push(obs);frame_check(obs);prefix.append(row)
                if i in CALLS:measured.append(obs)
            if frame_check.bad_ticks:raise RuntimeError("Rendered frame validation failed")
            if i in CALLS:
                np.testing.assert_array_equal(ends[0],state(env))
                height,width=policy.canvas_hw
                tol=session.state.aspect_tol
                if tol is None:tol=single_arm.ASPECT_TOL
                paired=[measured[ix] for ix in INDICES]
                views["observed"]=single_arm.tile_clip(
                    np.stack([o.exterior for o in paired]),np.stack([o.wrist for o in paired]),
                    height,width//2,tol,antialias=session.state.antialias,
                )[0].permute(1,2,3,0).byte().contiguous().numpy()
                assert views["observed"].shape==saved["imagined"][0].shape
                assert len(prefix)-len(raw)==21+24*(i-1)
                repeat=np.max(np.abs(saved["commands"][0]-saved["commands"][-1]))
                metadata=dict(task=task,scene_seed=seed,call=i,start_tick=len(prefix)-len(raw),
                    group="development",prompt=env.prompt,job=os.environ["SLURM_JOB_ID"],
                    restore_hash=digest(start),trajectory_verified=True,repeat_max_abs=float(repeat),
                    seconds=time.monotonic()-before,source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
                if not filename.exists():
                    out={k:np.stack([v[k] for v in values]) for k in values[0]}
                    with filename.with_suffix(".partial").open("wb") as f:
                        np.savez_compressed(f,**out,**saved,**views,metadata=json.dumps(metadata),
                            object_names=names_for(env),sampler_cells=CELLS,frame_indices=INDICES,
                            prefix=np.stack(prefix[:-len(raw)]))
                    filename.with_suffix(".partial").replace(filename)
                print("Verified",task,seed,i,"identical-seed maximum",repeat,flush=True)
    return True


def main():
    from praxis_sim.config import load_config
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--set",action="append",default=[])
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    cfg=load_config(args.config,[*args.set,"policy.type=model","viewer.enabled=false",
          "policy.decode_video=true","output.video=false","session.exec_horizon=null",
          "model.action_cuda_graphs=false","sampler.cfg_scale=1.0","session.seed=0",
          "task.time_limit_s=null","task.prompt=null","task.name=lift_cube"])
    if args.smoke:
        checking(cfg,SEEDS[0])
        return
    from praxis.sim.loop import check_model_paths,select_egl_device,ModelPolicy
    from record_praxis_research import lock
    import torch
    deadline=int(os.environ["SLURM_JOB_END_TIME"])
    args.output.mkdir(parents=True,exist_ok=True)
    with lock(args.output/".factorial.lock") as acquired:
        if not acquired:raise RuntimeError("The experiment is already active")
        check_model_paths(cfg);select_egl_device(cfg.render.egl_device)
        info=torch.cuda.get_device_properties(0)
        if info.total_memory<74*1024**3:raise RuntimeError("Expected an 80 GB or larger H100")
        if shutil.disk_usage(args.output).free<12*1024**3:raise OSError("Storage reserve")
        policy=ModelPolicy.from_config(cfg,"")
        try:
            for seed in SEEDS:
                for name in task_order():
                    if all((args.output/f"{name}-{seed}-{i}.npz").exists() for i in CALLS):continue
                    if time.time()+150>=deadline or shutil.disk_usage(args.output).free<9*1024**3:
                        print("Stopping before another independent group",flush=True)
                        return
                    cfg.task.name=name
                    print("Starting",name,seed,"GPU",info.name,flush=True)
                    if not group(cfg,policy,seed,args.output,deadline):return
        finally:
            policy.close()
    print("Completed full set",flush=True)


if __name__=="__main__":
    main()
