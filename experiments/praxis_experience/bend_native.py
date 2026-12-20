"""Alter the imagined motion on a mid-episode call with intact visual history.

The one-chunk context is exactly the final 21 executed images before the
current frame. Restore these from the previous record. Build the input from
that record alone. Only the last six video bins receive an edit. A zero edit
must reproduce the original policy actions exactly.
"""
from __future__ import annotations
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
from unittest.mock import patch

import numpy as np
import cpu_praxis as cpu
from bend_plan import CELLS, STEPS, sha
from native_tempo import T, schedule


def read(archive, item):
    folder = archive/item["key"]
    summary = json.loads((folder/"summary.json").read_text())
    k = item["call"]
    assert k > 0
    with np.load(folder/f"call_{k-1:03d}.npz", allow_pickle=False) as a:
        np.testing.assert_array_equal(a["observed_tick"][-22:], np.arange(item["tick"]-21, item["tick"]+1))
        assert int(a["seed"])+1 == item["seed"]
        images, pose, grip = (a[name][-22:] for name in ("observed_canvas", "observed_pose", "observed_grip"))
        assert images.shape == (22, 224, 832, 3) and images.dtype == np.uint8
        return cpu.observation(images, pose, grip), summary["prompt"]


def capture(pipe, prepared, session):
    import torch
    from praxis import model
    from praxis.sampler import VIDEO_SALT, seeded_normal, window_time_grid
    trunk = pipe.policy.backbone
    assert prepared.depth == 1 and len(prepared.cleans) == 1
    assert session.sampler.cfg_scale == 1. and session.sampler.cfg_video_scale == 4.
    np.testing.assert_allclose(window_time_grid(session.sampler.num_steps, session.sampler.t_shift), [1., T, 0.])
    assert not (session.overlap_expert or session.pair_cfg or session.sampler.cfg_batched)
    fwd, head, merge = trunk.forward_chunk_causal, model.run_expert_on_taps_k, model.guidance_combine
    expert, stages, video = [], [], []
    def forward(*a, **kw):
        stages.append((a, kw))
        return fwd(*a, **kw)
    def expert_call(module, taps, emb, rope, **kw):
        expert.append((module, kw))
        return head(module, taps, emb, rope, **kw)
    def combine(*a, **kw):
        v = merge(*a, **kw)
        if v.ndim == 5:
            video.append(v)
        return v
    with ExitStack() as ctx:
        ctx.enter_context(patch.object(trunk, "forward_chunk_causal", forward))
        ctx.enter_context(patch.object(model, "run_expert_on_taps_k", expert_call))
        ctx.enter_context(patch.object(model, "guidance_combine", combine))
        final, act, _ = session._sample(prepared)
    assert (len(expert), len(stages), len(video)) == (2, 4, 2)
    args, kw = stages[2]
    module, params = expert[-1]
    assert params["n_chunks"] == 2 and params["noised_actions"].shape[1] == 12
    assert args[3].shape[2] == video[0].shape[2] == 12
    assert args[2] is not None and kw["decode"]
    noise = seeded_normal(tuple(video[0].shape), session.seed+prepared.chunk_index, VIDEO_SALT)
    start = noise-video[0]
    middle = noise+(T-1.)*video[0]
    assert torch.equal(middle.to(args[3].dtype), args[3])
    assert torch.equal(noise.to(args[3].dtype), stages[0][0][3])
    assert torch.equal((middle-T*video[1])[:, :, -6:], final)
    edits = schedule(start[:, :, -6:].numpy(), final.numpy(), session.seed)
    def run(label):
        if label == "reference":
            return act, 0.
        z = middle.clone()
        z[:, :, -6:] += (1.-T)*torch.from_numpy(edits[label])
        updated = z.to(args[3].dtype)
        assert torch.equal(updated[:, :, :6], args[3][:, :, :6])
        size = (updated.float()-args[3].float()).norm().item()
        if label == "unchanged":
            assert size == 0.
        inputs = (*args[:3], updated, *args[4:])
        taps = fwd(*inputs, **dict(kw, decode=False)).taps
        opts = dict(params, global_spans=taps.global_spans, noised_span=taps.noised_span,
                    clean_span=taps.clean_span, frames_per_chunk=taps.frames_per_chunk,
                    tokens_per_frame=taps.tokens_per_frame)
        velocity = head(module, taps.taps, taps.embeddings, taps.rope_ids, **opts)
        result = (params["noised_actions"]-T*velocity.float())[:, -6:].contiguous()
        if label == "unchanged" and not torch.equal(result, act):
            raise ValueError(f"Replay mismatch: {(result-act).abs().max().item()}")
        return result, size
    return run


def run_case(pipe, archive, item, out, spec, end):
    from praxis import single_arm
    import torch
    path = out/(item["key"]+"-"+item["category"]+".npz")
    if path.exists():
        with np.load(path, allow_pickle=False) as f:
            assert str(f["spec"]) == spec and json.loads(str(f["item"])) == item
            np.testing.assert_array_equal(f["cells"], CELLS)
        return True
    obs, prompt = read(archive, item)
    s = pipe.session(prompt=prompt, seed=item["seed"], control_mode="droid_impedance",
                     max_context_chunks=1, exec_horizon=24, skip_last_video=False)
    s.overlap_expert = s.pair_cfg = False
    begin = time.monotonic()
    x = s.state.prepare(obs, 21)
    assert x.chunk_index == 0 and x.depth == 1 and len(x.boundary_poses) == 2
    cpu.log("Restored", path.stem, "tick", item["tick"], "depth", x.depth)
    generator = capture(pipe, x, s)
    cpu.log("Sampled reference", path.stem, round(time.monotonic()-begin, 2))
    commands, norms, amplitudes = [], [], []
    repeat = None
    for label in CELLS:
        if time.time() > end-50:
            return False
        a, size = generator(label)
        if label == "first_plus":
            repeat = a.clone()
        if label == "repeat":
            assert torch.equal(repeat, a)
        rows, rel = s.state.decode_actions(x, a)
        wire = s.state.rel_to_wire(rel, x.pose8_now)
        u = np.column_stack(single_arm.wire_to_arrays(wire))
        assert u.shape == (STEPS, 13) and rows.shape == (STEPS, 10)
        assert np.isfinite(u).all() and np.isfinite(rows).all()
        commands.append(u)
        norms.append(rows)
        amplitudes.append(size)
    assert s.state.chunk_index == 0
    partial = path.with_suffix("."+os.environ["SLURM_JOB_ID"]+".partial")
    elapsed = time.monotonic()-begin
    with partial.open("xb") as f:
        np.savez_compressed(f, spec=spec, item=json.dumps(item, sort_keys=True), cells=CELLS, commands=commands,
                            normalized=norms, amplitudes=amplitudes, elapsed=elapsed, prompt=prompt,
                            history=obs["robot_state.ee_pose"], grip=obs["grip"], job=os.environ["SLURM_JOB_ID"])
    partial.replace(path)
    cpu.log("Verified", path.name, round(elapsed, 2))
    return True


def main(root, out, ids, end):
    plan = Path(__file__).with_name("bend-plan.json")
    doc = json.loads(plan.read_text())
    assert all(sha(plan.with_name(k)) == h for k, h in doc["files"].items())
    if os.environ.get("SLURM_JOB_GPUS"):
        raise RuntimeError("CPU only")
    if shutil.disk_usage(root).free < 12*1024**3 or shutil.disk_usage("/tmp").free < 2*1024**3:
        raise OSError("Storage unavailable")
    archive = root/"runs/option-b-capture-v2"
    cfg = json.loads((archive/"settings.json").read_text())["config"]
    assert len(ids) == len(set(ids)) and min(ids) >= 0 and max(ids) < len(doc["samples"])
    out.mkdir(exist_ok=True, parents=True)
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    with tempfile.TemporaryDirectory(prefix="px-bend-", dir="/tmp") as cache:
        cpu.configure(Path(cache), int(os.environ["SLURM_CPUS_PER_TASK"]))
        cpu.validate()
        import torch
        with torch.inference_mode(), cpu.reference():
            pipe = cpu.load(root, cfg)
            for i in ids:
                if time.time() > end-270 or shutil.disk_usage(root).free < 8*1024**3:
                    return
                if not run_case(pipe, archive, doc["samples"][i], out, sha(plan), end):
                    return


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--ids", type=int, nargs="+", required=True)
    a = p.parse_args()
    main(a.root, a.out, a.ids, int(os.environ["SLURM_JOB_END_TIME"])-110)
