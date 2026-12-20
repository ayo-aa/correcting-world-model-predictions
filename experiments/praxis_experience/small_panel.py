"""Run the held task collection on a separate RTX A6000 series.

The A6000 reproduces its own draws, while commands differ across GPU types.
Keep a device-specific directory and record exactly which collector, checkpoint
placement and policy produced each group. Never emit task outcomes in the log.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

from collect_response import SETTINGS_SHA, sha
import critic_scenes
from critic_rollouts import output_lock, write_json
from single_device import single_loading

FOLDER = "critic-scenes-a6-v1"
WANTED = "NVIDIA RTX A6000"
PROGRAMS = ("single_device.py","praxis_device.py","pair_device.py","sequential_weights.py",
            "critic_scenes.py","contact_scenes.py","small_panel.py")


def prompts(cfg, schedule):
    """Only the reset instruction is needed to pre-encode the finite text set."""
    from placement_loop import environment
    cache = {}
    for task in dict.fromkeys(t for _, t, _ in schedule):
        with environment(cfg,task,render=False) as sim:
            for _, name, scene in schedule:
                if task == name:
                    sim.reset(scene)
                    assert scene not in cache and sim.prompt
                    cache[scene] = sim.prompt
    if len(cache)!=len(schedule):
        raise ValueError("Expected one text prompt per assigned reset")
    return cache


def prepare(root):
    from praxis_sim import gl
    gl.prepare(backend="egl",cache_dir=Path(os.environ["XDG_CACHE_HOME"]))
    torch.set_num_threads(1)
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)==WANTED
    path = root/"runs/option-b-capture-v2/settings.json"
    assert sha(path)==SETTINGS_SHA
    return json.loads(path.read_text())["config"]


def run(root):
    config = prepare(root)
    plan = list(critic_scenes.plan())
    instructions = prompts(config,plan)
    spec = dict(machine=WANTED, settings=SETTINGS_SHA, instructions={str(k):v for k,v in instructions.items()},
                scripts={key:sha(Path(__file__).with_name(key)) for key in PROGRAMS})
    out = root/"runs"/FOLDER
    with output_lock(out):
        before = out/"device.json"
        if before.exists():
            assert json.loads(before.read_text())==spec
        else:
            assert not any(out.glob("*.npz"))
            write_json(before,spec)
        if (out/"complete.json").exists():
            raise FileExistsError(out)
        with single_loading(instructions.values()) as state:
            try:
                critic_scenes.run(root,FOLDER)
                info = json.loads((out/"complete.json").read_text())
                assert [(r["role"],r["task"],r["scene"]) for r in info["rows"]]==plan
                assert all(sha(out/r["file"])==r["sha"] for r in info["rows"])
            finally:
                if state.slot is not None:
                    state.report.update(traffic=state.slot.traffic(), device=sha(before),
                                        peak_allocated=torch.cuda.max_memory_allocated())
                    write_json(out/("device-"+os.environ["SLURM_JOB_ID"]+".json"),state.report)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    run(parser.parse_args().root)
