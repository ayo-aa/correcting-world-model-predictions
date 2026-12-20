"""Run or resume a real native LP source-development pilot on one, two or four GPUs."""
import argparse
import json
import os
from pathlib import Path
import signal
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nndl_research.native_pilot import Pause, run_pilot


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir",type=Path,required=True)
    p.add_argument("--config",type=Path,help="Complete pilot configuration JSON, including local asset paths")
    for key in ("checkpoint","vae","text-encoder","sim-config","tracker-source","tracker-checkpoint"):
        p.add_argument("--"+key,type=Path)
    p.add_argument("--updates",type=int,default=4)
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--loss-scale", type=float, default=1.0)
    p.add_argument("--rgb-control", action="store_true",
                   help="Try a separately labelled RGB loss only after an exactly zero trajectory gradient")
    p.add_argument("--width",type=int,default=64)
    p.add_argument("--lr",type=float,default=0.001)
    p.add_argument("--forecast-phase",choices=["pre","post"],default="pre")
    p.add_argument("--set",action="append",default=[],help="Native config override")
    p.add_argument("--stop-before-end-s",type=float,default=120)
    p.add_argument("--wall-seconds",type=float,help="Optional remaining allocation time for this invocation")
    args=p.parse_args()
    if args.config:
        cfg=json.loads(args.config.read_text())
    else:
        keys=("checkpoint","vae","text_encoder","sim_config","tracker_source","tracker_checkpoint")
        if any(getattr(args,k) is None for k in keys):
            p.error("Supply --config or all six asset paths")
        cfg={("vae_weights" if k=="vae" else k):str(getattr(args,k).resolve()) for k in keys}
        cfg.update(updates=args.updates,seed=args.seed,width=args.width,lr=args.lr,
                   forecast_phase=args.forecast_phase,overrides=args.set)
        if args.rgb_control:
            cfg["rgb_control"] = True
        if args.loss_scale != 1.0:
            cfg["loss_scale"] = args.loss_scale
    deadline=float("inf")
    if os.getenv("SLURM_JOB_END_TIME"):
        deadline=float(os.environ["SLURM_JOB_END_TIME"])
    if args.wall_seconds is not None:
        deadline=min(deadline,time.time()+args.wall_seconds)
    pending=[]
    for sig in (signal.SIGTERM,signal.SIGUSR1,signal.SIGINT):
        signal.signal(sig,lambda number,frame: pending.append(signal.Signals(number).name))
    def pause():
        if pending or time.time() >= deadline-args.stop_before_end_s:
            raise Pause(pending[-1] if pending else "allocation time margin")
    try:
        print(json.dumps(run_pilot(cfg,args.run_dir,pause=pause),indent=2),flush=True)
    except Pause as error:
        print(f"Paused at a safe boundary ({error}). Resume with the same configuration.",flush=True)
        return 75
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
