"""Obtain paired policy samples at the same start across the Runway single-arm suite.

These are paired development episodes on two GPU types. Both samples for a given
scene use the same hardware. Hardware alone cannot explain a within-scene change.
"""
from pathlib import Path
import os
import argparse
import hashlib
import json
import shutil
import time
import numpy as np
from praxis_sim.config import load_config, to_dict
from praxis_sim.eval_suites import DROID_TASKS, HARD_TASKS
from praxis_sim.env import SimEnv
import record_praxis_research as record

TASKS = DROID_TASKS + HARD_TASKS


def state(env, bodies):
    d=env.data
    return dict(object_xyz=d.xpos[bodies].copy(),object_quat_wxyz=d.xquat[bodies].copy(),
                joint_target=env.arm.q_cmd.copy(),qpos=d.qpos.copy(),qvel=d.qvel.copy())


def check(config, seed):
    for task in TASKS:
        config.task.name = task
        c = config.env_config()
        c.render = False
        env = SimEnv(c)
        try:
            obs = env.reset(seed)
            names = record.body_names(env)
            ids = [env.model.body(o).id for o in names]
            assert state(env, ids)["object_xyz"].shape == (len(names), 3)
            print("CHECK",task,seed,obs.tick,env.max_ticks,names,env.prompt,flush=True)
        finally:
            env.close()


def init(cfg, path, seed, offset):
    cfg.session.seed=offset
    cfg.task.name=TASKS[0]
    path.mkdir(exist_ok=True,parents=True)
    identity=dict(config=to_dict(cfg),recorder_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         cases=[dict(task=t,seed=seed,split="pilot") for t in TASKS])
    record.configure(path,json.dumps(identity,indent=2,sort_keys=True))


def run(cfg, output, seed):
    from nndl_research.correction.distributed import sharded_policy_loading
    from praxis.sim.loop import ModelPolicy, check_model_paths, select_egl_device

    record.physical_state=state
    deadline=int(os.environ["SLURM_JOB_END_TIME"])
    check_model_paths(cfg)
    select_egl_device(cfg.render.egl_device)
    if not set(TASKS).isdisjoint({"","None"}) or len(set(TASKS))!=18:
        raise RuntimeError("Unexpected task inventory")
    record.SPLIT[seed]="pilot"
    for offset in (0,101):
        init(cfg,output/f"s{offset}",seed,offset)
    original_reset=ModelPolicy.reset

    def reset(model, env, episode_seed):
        original_reset(model,env,episode_seed)
        model.session.ctx_cache=model.session.overlap_expert=model.session.pair_cfg=False
        model.session.skip_last_video=False

    ModelPolicy.reset=reset
    with sharded_policy_loading(("cuda:0","cuda:1"),primary_reserve=18*1024**3):
        policy=ModelPolicy.from_config(cfg,"")
    try:
        longest=70.
        with record.lock(output/".worker.lock") as acquired:
            if not acquired:
                raise RuntimeError("Concurrent worker on this scene")
            for t,task in enumerate(TASKS):
                for offset in ((0,101) if (t+seed)%2==0 else (101,0)):
                    cfg.task.name=task
                    cfg.session.seed=policy.cfg.seed=offset
                    parent=output/f"s{offset}"
                    name=f"{task}-{seed}"
                    dest=parent/name
                    if dest.exists():
                        info=json.loads((dest/"summary.json").read_text())
                        if (info["sampler_offset"],info["task"],info["scene_seed"])!=(offset,task,seed):
                            raise RuntimeError("Prior run settings differ")
                        if info["ticks"]!=info["replayed_ticks"]:
                            raise RuntimeError("Incomplete publication")
                        continue
                    if deadline-time.time()<max(120,1.6*longest)+90 or shutil.disk_usage(output).free<12*1024**3:
                        print("Stopped before",name,"at a verified boundary.",flush=True)
                        return
                    folder=parent/f".{name}.{os.environ['SLURM_JOB_ID']}.partial"
                    folder.mkdir()
                    env=SimEnv(cfg.env_config())
                    try:
                        result=record.episode(cfg,env,policy,seed,folder)
                    finally:
                        env.close()
                    result["replayed_ticks"]=record.verify_replay(cfg,folder,result)
                    result["mode"]="paired-ffn-host-reference"
                    with np.load(folder/"call_000.npz",allow_pickle=False) as data:
                        if int(data["seed"])!=result["first_sampler_seed"]:
                            raise RuntimeError("Wrong sampler seed")
                        other=output/f"s{101-offset}"/name/"call_000.npz"
                        if other.exists():
                            with np.load(other,allow_pickle=False) as ref:
                                for key in ("qpos","qvel","observed_canvas"):
                                    np.testing.assert_array_equal(data[key][0],ref[key][0])
                                if np.array_equal(data["proposed_pose"],ref["proposed_pose"]):
                                    raise RuntimeError("Identical proposed motions for both samples")
                    (folder/"summary.json").write_text(json.dumps(result,default=lambda x:x.item(),allow_nan=False,indent=2))
                    folder.rename(dest)
                    longest=max(longest,result["wall_s"])
                    print("Published",dest,result["simulator"]["success"],result["wall_s"],flush=True)
    finally:
        policy.close()


def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--seed",type=int,required=True)
    args.add_argument("--root",type=Path,required=True)
    args.add_argument("--config",type=Path,required=True)
    args.add_argument("--assets",type=Path,required=True)
    args.add_argument("--check",action="store_true")
    a=args.parse_args()
    cfg=load_config(str(a.config),[f"model.checkpoint={a.root}/models/praxis-1-droid",
        f"model.vae_weights={a.root}/models/wan/Wan2.2_VAE.pth",f"model.text_encoder={a.root}/models/Qwen3.5-2B",
        f"scene.assets_dir={a.assets}","scene.download=false","task.time_limit_s=null","task.prompt=null",
        "policy.type=model","viewer.enabled=false","output.video=false","session.exec_horizon=null",
        "policy.decode_video=true","model.action_cuda_graphs=false","sampler.cfg_scale=1.0",
        f"episodes.seeds=[{a.seed}]","model.routed_precision=bf16"])
    check(cfg,a.seed)
    if not a.check:
        run(cfg,a.root/"runs"/f"experience-breadth-{a.seed}",a.seed)


if __name__=="__main__":
    main()
