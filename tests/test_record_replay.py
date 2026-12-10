from dataclasses import asdict, dataclass
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from nndl_research.correction import ResidualCorrector
from nndl_research.correction import record_replay as bridge
from nndl_research.data import validate_record
from test_data import example


def test_first_call_record_replay_and_parity_failures(monkeypatch):
    vendor = os.environ.get("PRAXIS_SOURCE", str(Path(__file__).resolve().parents[1]/"vendor/praxis-1-oss"))
    monkeypatch.syspath_prepend(vendor)
    from praxis import single_arm
    from praxis.robot_io import NormStats

    @dataclass
    class Settings:
        num_steps: int = 2
        guided: bool = True
    cfg = dict(backbone={"encoder": {}, "decoder": {}, "attention": {"backend": "flash"}},
               chunking={"latents_per_chunk": 6})
    policy = SimpleNamespace(config=cfg, dtype=torch.bfloat16,
                             backbone=SimpleNamespace(encoder=SimpleNamespace(registers=torch.zeros(1, 4, 2))))
    stats = NormStats(-np.ones(10, np.float32), np.ones(10, np.float32),
                      np.zeros(10, np.float32), np.ones(10, np.float32))
    state = SimpleNamespace(stats=stats, dims=single_arm.Q99_DIMS, frame=single_arm.TURNED_FLANGE, fps=15)
    text = torch.randn(1, 2, 4).bfloat16()
    anchor = torch.zeros(1, 192, 1, 1, 1).bfloat16()
    inp = dict(text_embedding=text, anchor=anchor, cleans=[], proprio_all=torch.zeros(1, 1, 10),
               pose_now=np.array([0., 0., 0., 1., 0., 0., 0., 0.]))
    session = SimpleNamespace(sampler=Settings(), state=state, pipe=SimpleNamespace(encode_uncond_text=lambda: text*0))
    latent = torch.ones(1, 192, 6, 1, 1)
    action = torch.zeros(1, 6, 4, 10)
    action[..., 3] = 1
    action[..., 7] = 1
    action = action.reshape(1, 6, 40)
    rows, rel = single_arm.decode_actions(action, stats, 0, state.dims)
    pose, grip = single_arm.wire_to_arrays(single_arm.rel10_to_wire(rel, inp["pose_now"], 1/15, frame=state.frame))
    result = SimpleNamespace(depth=0, inputs=inp, pred_video_latent=latent, pred_action_norm=action,
                             action_rows_norm=rows)
    arrays, dtypes = bridge.capture_call_arrays(session, result)
    r = example()
    m, a = r.metadata, r.arrays
    model_context = bridge.capture_model_context(policy, "test-vae")
    policy.config["backbone"]["encoder"]["attention_backend"] = "flash"
    assert bridge.capture_model_context(policy, "test-vae") == model_context
    m.update(native_horizon=21, native_replay=model_context, native_sampler=asdict(session.sampler),
             replay_dtypes=dtypes, adapter_revision="frozen", sampling_status="incomplete",
             sampling_incomplete_reason="numerical audit pending",
             sampler_settings=dict(decoder_impl="reference", ctx_cache=False, overlap_expert=False,
                                   pair_cfg=False, torch_version=str(torch.__version__)))
    a.update(arrays)
    a.update(forecast_rgb=np.full((21, 3, 4, 3), 127, np.uint8),
             forecast_wrist_rgb=np.full((21, 3, 4, 3), 63, np.uint8),
             forecast_tick=np.arange(10, 31), command_tick=np.arange(10, 31), command_pose=pose,
             command_grip=grip, sampling_video_rng=torch.Generator().manual_seed(0).get_state().numpy(),
             sampling_action_rng=torch.Generator().manual_seed(1).get_state().numpy())
    validate_record(r)
    adapter = ResidualCorrector(2, 3)
    def sample(p, model, **kw):
        assert torch.equal(kw["text"], text) and kw["text"].dtype == torch.bfloat16
        assert kw["cleans"] == [] and kw["seed"] == 0 and kw["settings"].num_steps == 2
        delta = model(torch.zeros(1, 1, 2), torch.ones(1, 1, dtype=torch.bool)).sum()
        return latent + delta, action
    def decode(vae, lat, cleans, **kw):
        assert kw == dict(action_rows=21, commands=21)
        tile = lat.mean().expand(21, 3, 3, 4)
        return torch.cat([tile * .5, tile * .25], dim=-1)
    def tracker(start, frames, query):
        assert start.shape == (3, 3, 4) and query.shape == (2,)
        return frames.mean(dim=(1, 2, 3))[:, None] + query
    monkeypatch.setattr(bridge, "_sampler_settings", lambda c: Settings(**c))
    monkeypatch.setattr(bridge, "replay_native_latents", sample)
    monkeypatch.setattr(bridge, "decode_native_rgb", decode)
    replay = bridge.NativeRecordReplay(policy, object(), tracker, backbone_id="fixture", regime="L", revision=0,
                                       vae_sha256="test-vae", expected_phase="pre")
    output = replay(r, adapter)
    output.predicted_xy_px.sum().backward()
    assert adapter.up.bias.grad.norm() > 0
    assert np.array_equal(output.command_pose.numpy(), pose)
    assert np.array_equal(output.forecast_wrist_rgb.numpy(), a["forecast_wrist_rgb"])
    assert m["sampling_status"] == "incomplete"
    for key in ("forecast_rgb", "forecast_wrist_rgb", "command_grip", "command_pose"):
        original = a[key].copy()
        a[key].flat[0] += 1
        with pytest.raises(ValueError, match="differs from collection"):
            replay(r, adapter)
        a[key] = original
    m["replay_dtypes"]["sampling_anchor"] = "torch.float16"
    with pytest.raises(ValueError, match="stored dtype"):
        replay(r, adapter)
    m["replay_dtypes"]["sampling_anchor"] = "torch.bfloat16"
    a["sampling_video_rng"][0] ^= 1
    with pytest.raises(ValueError, match="generator state"):
        replay(r, adapter)
    a["sampling_video_rng"][0] ^= 1
    a["sampling_clean_count"] = np.array(1)
    with pytest.raises(ValueError, match="empty clean history"):
        replay(r, adapter)
    a["sampling_clean_count"] = np.array(0)
    replay.expected_phase = "post"
    with pytest.raises(ValueError, match="frame convention"):
        replay(r, adapter)
    replay.expected_phase = "pre"
    a["sampling_anchor"].flat[0] = 0.1234567
    with pytest.raises(ValueError, match="BF16 values changed"):
        replay(r, adapter)
    a["sampling_anchor"].flat[0] = 0
    m["native_replay"] = {**m["native_replay"], "vae_sha256": "different"}
    with pytest.raises(ValueError, match="captured model"):
        replay(r, adapter)
    assert m["sampling_status"] == "incomplete"
