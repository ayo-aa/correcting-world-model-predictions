import ast
import hashlib
import os
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from nndl_research.correction import (
    ResidualCorrector, SceneTrajectory, correct_native_encoder, load_adapter,
    save_adapter, source_balanced_loss, step_if_visible,
)


def test_identity_mask_dtype_and_gradient():
    torch.manual_seed(8)
    adapter = ResidualCorrector(4, 3)
    tokens = torch.randn(2, 5, 4, dtype=torch.bfloat16)
    mask = torch.tensor([[True, False, True, False, False], [False, True, False, True, True]])
    decoder = nn.Linear(4, 2, bias=False).requires_grad_(False)
    with torch.no_grad():
        decoder.weight.fill_(0.25)
    frozen = decoder.weight.clone()
    initial = adapter(tokens, mask)
    assert initial.dtype == tokens.dtype and torch.equal(initial, tokens)
    decoder(initial.float()).sum().backward()
    assert adapter.up.weight.grad.abs().sum() > 0
    assert adapter.down.weight.grad.abs().sum() == 0
    assert decoder.weight.grad is None and torch.equal(frozen, decoder.weight)
    with torch.no_grad():
        adapter.up.weight.fill_(0.3)
        adapter.up.bias.fill_(1)
    adapter.zero_grad()
    changed = adapter(tokens, mask)
    assert torch.equal(changed[~mask], tokens[~mask])
    assert not torch.equal(changed[mask], tokens[mask])
    decoder(changed.float()).sum().backward()
    assert adapter.down.weight.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        adapter(tokens, mask[0])
    with pytest.raises(ValueError):
        adapter(tokens, mask.float())
    with pytest.raises(TypeError):
        adapter(tokens.long(), mask)


def test_loss_averaging_and_empty_optimizer():
    adapter = nn.Parameter(torch.tensor(1.0))
    predicted = adapter * torch.tensor([[10., 20.], [float("nan"), float("nan")]])
    # Each eligible coordinate differs by one normalized image extent.
    target = torch.zeros_like(predicted, requires_grad=True)
    def scene(task, mask):
        return SceneTrajectory(task, predicted, target, torch.tensor(mask), (21, 11))
    lift = scene("lift", [True, False])
    empty = scene("lift", [False, False])
    push = scene("push", [True, False])
    batch = source_balanced_loss([lift, empty, push], "LP")
    assert batch.value.item() == pytest.approx(0.375)
    assert (batch.executions, batch.visible_frames) == (3, 2)
    opt = torch.optim.AdamW([adapter], lr=0.1)
    # A masked undefined model input can still yield a NaN gradient upstream.
    # Use a finite input for the optimizer state test.
    predicted = adapter * torch.tensor([[10., 20.], [0., 0.]])
    batch = source_balanced_loss([scene("lift", [True, False])], "L")
    assert step_if_visible(batch, opt)
    before = adapter.detach().clone()
    state = {k: v.clone() for k, v in opt.state[adapter].items()}
    batch = source_balanced_loss([empty], "L")
    assert batch.value.item() == 0 and batch.executions == 1
    assert not step_if_visible(batch, opt)
    assert adapter.grad is None and target.grad is None and torch.equal(before, adapter)
    assert all(torch.equal(v, opt.state[adapter][k]) for k, v in state.items())
    with pytest.raises(ValueError):
        source_balanced_loss([push], "LP")
    with pytest.raises(ValueError):
        source_balanced_loss([scene("drawer", [False, False])], "L")


def test_checkpoint_roundtrip(tmp_path):
    adapter = ResidualCorrector(4, 2).to(torch.bfloat16)
    dst = tmp_path / "adapter.pt"
    identity = save_adapter(dst, adapter, regime="LP", revision=4, backbone_id="tiny")
    loaded, metadata, actual = load_adapter(dst, backbone_id="tiny", regime="LP")
    assert actual == identity and metadata["revision"] == 4
    assert all(torch.equal(a, b) for a, b in zip(adapter.parameters(), loaded.parameters()))
    with pytest.raises(ValueError):
        load_adapter(dst, backbone_id="different", regime="LP")
    data = torch.load(dst, weights_only=True)
    data["weights"]["up.bias"].add_(1)
    torch.save(data, dst)
    with pytest.raises(ValueError, match="identity"):
        load_adapter(dst, backbone_id="tiny", regime="LP")


def test_pinned_encoder_token_assembly():
    """Execute the vendor's generator verbatim with small CPU projection/core stand-ins."""
    vendor = Path(os.environ.get("PRAXIS_SOURCE", Path(__file__).resolve().parents[1] / "vendor/praxis-1-oss"))
    src = vendor / "praxis/backbone.py"
    source = src.read_bytes()
    assert hashlib.sha256(source).hexdigest() == "e44f88163796a786769c928db0ae8b4cb3bc2dfdbf472a0895e9f8d48f262133", "supply the pinned checkout via PRAXIS_SOURCE"
    tree = ast.parse(source)
    tower = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "EncoderTower")
    module = ast.Module([ast.ImportFrom("__future__", [ast.alias("annotations")], 0),
                         next(n for n in tower.body if isinstance(n, ast.FunctionDef) and n.name == "forward_chunk_causal_gen")], [])
    namespace = dict(
        torch=torch, VIDEO="video", TEXT="text", TapFeatures=lambda **kw: SimpleNamespace(**kw),
        NV=SimpleNamespace(set_block=lambda *a: None, op=lambda *a, **kw: nullcontext()),
        _cached_positions=lambda *args: None, _full_blocks=lambda *args: False,
    )
    exec(compile(ast.fix_missing_locations(module), str(src), "exec"), namespace)

    class Tower(nn.Module):
        forward_chunk_causal_gen = namespace["forward_chunk_causal_gen"]
        positive_zero_residual_add = False
        tap_blocks = ()
        def __init__(self):
            super().__init__()
            self.registers = nn.Parameter(torch.zeros(1, 1, 2), requires_grad=False)
            self.input_projections = {"video": lambda x: x.movedim(1, -1), "text": nn.Identity()}
            self.output_projections = {"video": nn.Identity()}
            self.t_embedding = nn.Identity()
            self._tf_masks = SimpleNamespace(get=lambda *a: None, block_size=128)
            self.core = nn.Identity()
        def _chunk_modulate(self, flat, emb, counts):
            return flat
        def _core_gen(self, paired, x, *args):
            yield from ()
            return x * 2, [x * 2]

    encoder = Tower()
    text = torch.zeros(1, 2, 2)
    anchor = torch.zeros(1, 2, 1, 1, 2)
    noised = torch.zeros(1, 2, 4, 1, 2)
    clean = torch.zeros(1, 2, 2, 1, 2)
    t = torch.ones(1, 2)
    def run():
        gen = encoder.forward_chunk_causal_gen(text, anchor, clean, noised, t)
        with pytest.raises(StopIteration) as stop:
            next(gen)
        return stop.value.value
    adapter = ResidualCorrector(2, 2)
    with torch.no_grad():
        adapter.up.bias.fill_(1)
    baseline, _ = run()
    with correct_native_encoder(encoder, adapter):
        cond, features = run()
    start, length = features.noised_span
    expected = torch.zeros_like(features.embeddings)
    expected[:, start + length // 2:start + length] = 1
    assert torch.equal(features.embeddings, expected)
    assert torch.equal(features.taps[0], 2 * expected)
    assert torch.equal(cond[:, :2], baseline[:, :2])
    assert torch.all(cond[:, 2:] == 2)
    cond.sum().backward()
    assert torch.all(adapter.up.bias.grad > 0)
    restored, _ = run()
    assert torch.equal(restored, baseline)


def test_reference_decoder_rows_and_gradient():
    from nndl_research.correction.native import decode_native_rgb

    class VAE(nn.Module):
        _decoder_controller = None

        @torch.no_grad()
        def decode_unit(self, latent):
            return latent.repeat(1, 3, 1, 1, 1)

    vae = VAE()
    current = torch.tensor([0.2, 0.4]).reshape(1, 1, 2, 1, 1).requires_grad_()
    previous = torch.zeros(1, 1, 2, 1, 1)
    with torch.no_grad():
        rgb = decode_native_rgb(vae, current, [previous], action_rows=2, commands=1)
    assert rgb.shape == (1, 3, 1, 1) and torch.allclose(rgb, torch.full_like(rgb, 0.6))
    rgb.sum().backward()
    assert torch.equal(current.grad.flatten(), torch.tensor([1.5, 0.0]))
    with pytest.raises(ValueError):
        decode_native_rgb(vae, current, [], action_rows=3, commands=3)


def test_fixture_safe_load(tmp_path, monkeypatch):
    import sys
    from dataclasses import dataclass
    import numpy as np
    from nndl_research.correction.native import save_native_fixture

    monkeypatch.setitem(sys.modules, "praxis", SimpleNamespace(single_arm=SimpleNamespace(
        wire_to_arrays=lambda commands: (np.ones((1, 12), np.float32), np.zeros(1, np.float32)))))
    @dataclass
    class Settings:
        guided: bool = False
    @dataclass
    class Frame:
        tool_offset: float = 0
    @dataclass
    class Stats:
        action_q01: np.ndarray
    state = SimpleNamespace(dims=np.array([0, 1]), fps=15., frame=Frame(),
                            stats=Stats(np.zeros(2, np.float32)))
    with torch.inference_mode():
        latent = torch.ones(1, 2, 1, 1, 1)
        inputs = dict(text_embedding=torch.ones(1, 2, 2), anchor=latent, cleans=[],
                      proprio_all=torch.ones(1, 1, 2), pose_now=np.ones(8))
        result = SimpleNamespace(inputs=inputs, pred_video_latent=latent, pred_action_norm=torch.zeros(1, 1, 2),
                                 action_rows_norm=[0], commands=[1], depth=0, seed=3)
        policy = SimpleNamespace(config={"backbone": {"attention": {"backend": "flash"},
                                                    "encoder": {}, "decoder": {"attention_backend": "triton"}}})
        session = SimpleNamespace(sampler=Settings(), state=state, pipe=SimpleNamespace(policy=policy),
                                  decode_video=lambda result: torch.zeros(1, 3, 1, 1, dtype=torch.uint8))
        save_native_fixture(tmp_path / "source.pt", session, result)
    loaded = torch.load(tmp_path / "source.pt", weights_only=True)
    assert loaded["attention_backends"] == {"encoder": "flash", "decoder": "triton"}
    assert loaded["seed"] == 3 and loaded["expected_rgb"].shape == (1, 3, 1, 1)
    assert not loaded["anchor"].is_inference() and loaded["anchor"].device.type == "cpu"
    assert torch.equal(loaded["command_context"]["expected_grips"], torch.zeros(1))


def test_validated_execution_prefix_supplies_loss():
    from test_data import example

    record = example()
    pred = torch.zeros(3, 2, requires_grad=True)
    scene = SceneTrajectory.from_record(record, pred)
    loss = source_balanced_loss([scene], "L")
    loss.value.backward()
    assert loss.visible_frames == 2 and loss.executions == 1
    assert torch.all(pred.grad[:2] < 0) and torch.all(pred.grad[2] == 0)
    with pytest.raises(ValueError, match="every forecast row"):
        SceneTrajectory.from_record(record, pred[:2])


def test_fresh_batch_replays_claims_updates_and_skips_empty(tmp_path):
    from test_data import example
    from nndl_research.correction import ReplayOutput, train_fresh_batch

    adapter = ResidualCorrector(2, 4)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=0.1)
    ledger = tmp_path / "claims.sqlite"
    check = tmp_path / "revision-1.pt"
    options = dict(adapter=adapter, optimizer=optimizer, assignments={"fixture": "train"}, regime="L",
                   revision=0, backbone_id="fixture", ledger=ledger, checkpoint=check)
    def replay(record, model):
        inputs = torch.zeros(1, 3, 2)
        positions = model(inputs, torch.ones(1, 3, dtype=torch.bool))[0]
        arrays = record.arrays
        return ReplayOutput(*(torch.from_numpy(arrays[k]) for k in
                              ("forecast_rgb", "command_pose", "command_grip")), positions)
    record = example()
    record.metadata["adapter_revision"] = "frozen"
    before = {k: v.clone() for k, v in adapter.state_dict().items()}
    def mismatch(record, model):
        from dataclasses import replace
        result = replay(record, model)
        return replace(result, command_grip=result.command_grip + 0.1)
    with pytest.raises(ValueError, match="command_grip"):
        train_fresh_batch(records=[record], replay=mismatch, **options)
    assert not check.exists() and not ledger.exists() and len(optimizer.state) == 0
    assert all(torch.equal(before[k], v) for k, v in adapter.state_dict().items())
    result = train_fresh_batch(records=[record], replay=replay, **options)
    loaded, metadata, digest = load_adapter(check, backbone_id="fixture", regime="L")
    assert result.updated and result.executions == 1 and result.visible_frames == 2
    assert digest == result.adapter_identity and metadata["revision"] == result.revision == 1
    assert torch.equal(loaded.up.weight, adapter.up.weight)
    assert not torch.equal(before["up.bias"], adapter.up.bias)
    options.update(revision=1, checkpoint=tmp_path / "revision-2.pt")
    with pytest.raises(ValueError, match="initial zero-output"):
        train_fresh_batch(records=[record], replay=replay, **options)
    # A repeated attempt ID with a changed revision still hits the persistent consumption ledger.
    record.metadata["adapter_revision"] = digest
    with pytest.raises(ValueError, match="already consumed"):
        train_fresh_batch(records=[record], replay=replay, **options)
    empty = example(identity="empty")
    empty.metadata["adapter_revision"] = digest
    empty.arrays["executed_visible"][:] = False
    weights = {k: v.clone() for k, v in adapter.state_dict().items()}
    moments = {p: {k: v.clone() for k, v in state.items()} for p, state in optimizer.state.items()}
    result = train_fresh_batch(records=[empty], replay=replay, **options)
    assert not result.updated and result.revision == 1 and result.adapter_identity == digest
    assert result.visible_frames == 0 and result.executions == 1 and result.loss == 0
    assert not options["checkpoint"].exists()
    assert all(torch.equal(v, adapter.state_dict()[k]) for k, v in weights.items())
    assert all(torch.equal(v, optimizer.state[p][k]) for p, state in moments.items() for k, v in state.items())
    with pytest.raises(ValueError, match="already consumed"):
        train_fresh_batch(records=[empty], replay=replay, **options)


def test_streamed_joint_gradient_and_checkpoint_failure(tmp_path, monkeypatch):
    from copy import deepcopy
    from test_data import example
    from nndl_research.correction import ReplayOutput, ReplayTolerances, train_fresh_batch
    from nndl_research.correction import training

    records = [example(task, f"{task}-{index}") for task in ["lift", "push"] for index in range(2)]
    for record in records:
        record.metadata["adapter_revision"] = "frozen"
    records[1].arrays["executed_visible"][:] = False
    adapter = ResidualCorrector(2, 3)
    expected = deepcopy(adapter)
    optimizer = torch.optim.SGD(adapter.parameters(), lr=0.1)
    reference_optimizer = torch.optim.SGD(expected.parameters(), lr=0.1)
    def replay(record, model):
        tokens = torch.ones(1, 3, 2) * (1 if record.metadata["task"] == "lift" else 2)
        xy = model(tokens, torch.ones(1, 3, dtype=torch.bool))[0]
        arrays = record.arrays
        return ReplayOutput(torch.from_numpy(arrays["forecast_rgb"]), torch.from_numpy(arrays["command_pose"]),
                            torch.from_numpy(arrays["command_grip"]) + 0.1, xy)
    reference = source_balanced_loss([SceneTrajectory.from_record(r, replay(r, expected).predicted_xy_px)
                                      for r in records], "LP")
    step_if_visible(reference, reference_optimizer)
    opts = dict(adapter=adapter, optimizer=optimizer, records=records, assignments={"fixture": "train"},
                regime="LP", revision=0, backbone_id="fixture", ledger=tmp_path / "claims",
                checkpoint=tmp_path / "adapter.pt", replay=replay, tolerances=ReplayTolerances(command_grip=0.11))
    result = train_fresh_batch(**opts)
    assert result.loss == pytest.approx(reference.value.item()) and result.executions == 4
    for actual, target in zip(adapter.parameters(), expected.parameters(), strict=True):
        torch.testing.assert_close(actual, target)
    for record in records:
        record.metadata["attempt_id"] += "-later"
        record.metadata["adapter_revision"] = result.adapter_identity
    opts.update(revision=1, checkpoint=tmp_path / "later.pt")
    def broken_save(*args, **kwargs):
        raise OSError("failed checkpoint publication")
    monkeypatch.setattr(training, "save_adapter", broken_save)
    before = deepcopy(adapter.state_dict())
    with pytest.raises(OSError, match="publication"):
        train_fresh_batch(**opts)
    assert all(torch.equal(v, adapter.state_dict()[k]) for k, v in before.items())
    assert not opts["checkpoint"].exists()
    with pytest.raises(ValueError, match="already consumed"):
        train_fresh_batch(**opts)


def test_dual_camera_replay_checks_wrist_image():
    from dataclasses import replace
    from test_data import example
    from nndl_research.correction.training import ReplayOutput, ReplayTolerances, _match
    record = example()
    record.arrays["forecast_wrist_rgb"] = record.arrays["forecast_rgb"].copy()
    replay = ReplayOutput(*(torch.from_numpy(record.arrays[k]) for k in
                            ("forecast_rgb", "command_pose", "command_grip")), torch.zeros(3, 2))
    with pytest.raises(ValueError, match="wrist forecast"):
        _match(record, replay, ReplayTolerances())
    wrist = torch.from_numpy(record.arrays["forecast_wrist_rgb"])
    with pytest.raises(ValueError, match="replay mismatch for forecast_wrist_rgb"):
        _match(record, replace(replay, forecast_wrist_rgb=wrist + 1), ReplayTolerances())
    _match(record, replace(replay, forecast_wrist_rgb=wrist), ReplayTolerances())


def test_rgb_control_phase_alignment_and_source_weighting():
    from test_data import example
    from nndl_research.correction import whole_frame_rgb_loss
    from nndl_research.data import failed_generation_record

    lift, push = example("lift"), example("push")
    push.arrays["executed_visible"][:] = False
    push.metadata["forecast_phase"] = "post"
    push.arrays["forecast_tick"] += 1
    # The last executed post-action observation differs from its pre-action frame.
    push.arrays["post_rgb"] = push.arrays["post_rgb"].copy()
    push.arrays["post_rgb"][1] = 255
    start = {k: v for k, v in lift.arrays.items() if k.startswith(("history_", "sampling_", "scene_"))
             or k in ("world_to_pixel", "query_xy_px")}
    failed = failed_generation_record(lift.metadata, start, reason="generation failed")
    forecast = torch.ones(3, 3, 3, 4, requires_grad=True)
    empty = torch.empty(0, 3, 3, 4)
    # Lift has scene losses 1 and 0. Push has one scene loss of 1/2.
    result = whole_frame_rgb_loss([(lift, forecast), (failed, empty), (push, forecast)], "LP")
    assert result.executions == 3 and result.aligned_frames == 4
    assert result.value.item() == pytest.approx(0.5)
    result.value.backward()
    assert forecast.grad[0].sum() > forecast.grad[1].sum() > 0
    assert forecast.grad[2].count_nonzero() == 0
    zero = whole_frame_rgb_loss([(failed, empty)], "L")
    assert zero.executions == 1 and zero.aligned_frames == 0 and zero.value.item() == 0
    with pytest.raises(TypeError):
        whole_frame_rgb_loss([(lift, forecast.byte())], "L")
    with pytest.raises(ValueError, match="finite"):
        whole_frame_rgb_loss([(lift, forecast * 2)], "L")
    with pytest.raises(ValueError, match="every source"):
        whole_frame_rgb_loss([(lift, forecast)], "LP")


def test_shared_native_collection_matches_replay_and_measures_stock():
    from types import SimpleNamespace
    from nndl_research.correction.native import capture_gradient_profile, replay_native_latents

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("registers", torch.zeros(1, 1, 2))

        def _chunk_modulate(self, flat, embedding, chunks):
            return flat.clone()

        def forward_chunk_causal_gen(self, text, anchor, clean, noised, timesteps,
                                     rope_shifts=(0, 0, 0), ctx=None, paired=False):
            tokens = self._chunk_modulate(noised, None, [1])
            yield tokens + (0 if torch.is_grad_enabled() and tokens.requires_grad else 0.25)

    class Policy(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = nn.Module()
            self.backbone.encoder = Encoder()

        @torch.no_grad()
        def sample_window_joint(self, text, text_uncond, anchor, cleans, proprio_all, seed, settings, **flags):
            gen = self.backbone.encoder.forward_chunk_causal_gen(text, anchor, None, anchor, anchor[:, :, 0])
            value, = list(gen)
            return value.reshape(1, 1, 1, 1, 2), value

    class Vae(nn.Module):
        _decoder_controller = None

        @torch.no_grad()
        def decode_unit(self, latent):
            return latent.expand(-1, 3, -1, -1, -1)

        def decode(self, latent):
            return ((self.decode_unit(latent)[0].transpose(0, 1) * .5 + .5) * 255).byte()

    class Session:
        @torch.inference_mode()
        def step(self, history):
            latent, action = self.pipe.policy.sample_window_joint(**history)
            return SimpleNamespace(pred_video_latent=latent, pred_action_norm=action, action_rows_norm=[0],
                                   commands=[0], inputs={"cleans":[]})

    session = Session()
    policy = Policy()
    session.pipe = SimpleNamespace(policy=policy, vae=Vae())
    x = torch.full((1, 1, 2), .125)
    inputs = dict(text=x, text_uncond=None, anchor=x, cleans=[], proprio_all=x, seed=0, settings=None)
    frozen, pixels, stock = capture_gradient_profile(session, inputs, None)
    adapter = ResidualCorrector(2, 2)
    current, new_pixels, empty = capture_gradient_profile(session, inputs, adapter)
    assert empty is None and stock["latent_max_abs"] == .25
    assert stock["exterior_changed_rgb_values"] == stock["wrist_changed_rgb_values"] == 3
    assert torch.equal(pixels, new_pixels) and torch.equal(frozen.pred_video_latent, current.pred_video_latent)
    assert not frozen.pred_video_latent.requires_grad and not current.pred_action_norm.requires_grad
    latent, action = replay_native_latents(policy, adapter, **inputs)
    assert torch.equal(action, current.pred_action_norm)
    latent.sum().backward()
    assert adapter.up.bias.grad.abs().sum().item() > 0
