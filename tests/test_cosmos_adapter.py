"""CPU contract tests. The live GPU probe checks the pretrained network separately."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from nndl_research.cosmos.adapter import (
    FinalCall,
    FutureTokenAdapter,
    apply_once,
    decode_proprio,
    endpoint_video,
)
from nndl_research.cosmos.backend import CosmosBackend, Replay


def test_zero_identity_and_shared_camera_only_residual():
    adapter = FutureTokenAdapter(8, 3)
    tokens = torch.randn(2, 9, 3, 2, 8).bfloat16()
    assert torch.equal(adapter(tokens), tokens)
    with torch.no_grad():
        adapter.up.bias.fill_(0.5)
    actual = adapter(tokens)
    assert actual.dtype == tokens.dtype
    assert torch.equal(actual[:, :6], tokens[:, :6])
    assert torch.equal(actual[:, 8:], tokens[:, 8:])
    assert torch.equal(actual[:, 6:8], (tokens[:, 6:8].float() + 0.5).bfloat16())
    with pytest.raises(ValueError):
        adapter(tokens[:, :-1])


class Solver(nn.Module):
    def forward(self, denoise, initial, num_steps):
        for i in range(num_steps):
            initial = denoise(initial, initial.new_tensor([num_steps - i]))
        return initial


def test_sampler_observer_preserves_prefix_and_releases_hooks():
    solver, embedder = Solver(), nn.Identity()
    adapter = FutureTokenAdapter(8, 3)
    with torch.no_grad():
        adapter.up.bias.fill_(1)
    initial = torch.zeros(1, 9, 1, 1, 8)
    seen = []

    def denoise(x, sigma):
        y = embedder(x) + sigma
        seen.append(y.clone())
        return y

    capture = FinalCall(5, embedder, adapter)
    with torch.inference_mode(), capture.capture(solver):
        final = solver(denoise, initial, num_steps=5)
    assert [item.unique().tolist() for item in seen[:-1]] == [[5], [9], [12], [14]]
    assert torch.equal(capture.noise, seen[-2])
    assert capture.sigma.item() == 1 and not torch.is_inference(capture.sigma)
    assert not torch.is_inference(capture.noise) and not capture.noise.requires_grad
    assert torch.equal(final, adapter(torch.full_like(initial, 15)))
    assert torch.equal(solver(denoise, initial, num_steps=5), torch.full_like(initial, 15))
    with pytest.raises(RuntimeError, match="denoiser calls"):
        with FinalCall(5, embedder, adapter).capture(solver):
            solver(denoise, initial, num_steps=3)
    with pytest.raises(RuntimeError, match="one patch embedding"):
        with apply_once(embedder, adapter):
            embedder(initial)
            embedder(initial)
    assert torch.equal(embedder(initial), initial)
    with pytest.raises(ValueError):
        FinalCall(2, embedder, adapter)


def test_target_retains_current_video_and_repeats_endpoint_views():
    context = torch.randn(1, 3, 33, 4, 4).bfloat16()
    original = context.clone()
    views = torch.zeros(2, 4, 4, 3, dtype=torch.uint8)
    views[1] = 255
    target = endpoint_video(context, views)
    assert torch.equal(context, original)
    assert torch.equal(target[:, :, :21], original[:, :, :21])
    assert torch.equal(target[:, :, 29:], original[:, :, 29:])
    assert torch.all(target[:, :, 21:25] == -1)
    assert torch.all(target[:, :, 25:29] == 1)


def test_proprio_averages_complete_repeats_and_excludes_partial_tail():
    latent = torch.zeros(1, 16, 9, 28, 28)
    flat = torch.arange(16 * 28 * 28) % 9
    flat[-(len(flat) % 9) :] = -100
    latent[:, :, 5] = flat.reshape(16, 28, 28)
    assert torch.equal(decode_proprio(latent), torch.arange(9)[None].float())


class TinyPolicy(nn.Module):
    """A deterministic differentiable fixture with explicit cross-slot mixing."""

    def __init__(self):
        super().__init__()
        self.net = nn.Module()
        self.net.x_embedder = nn.Identity()
        self.scale = nn.Parameter(torch.tensor(0.5), requires_grad=False)
        self.tokenizer = SimpleNamespace(model=SimpleNamespace(model=nn.Identity()))

    def get_x0_fn_from_batch(self, batch, *, skip_vae_encoding, previous_generated_latent):
        assert skip_vae_encoding

        def denoise(x, sigma):
            patches = self.net.x_embedder(x.permute(0, 2, 3, 4, 1))
            mixed = patches + self.scale * patches.mean(1, keepdim=True)
            return mixed.permute(0, 4, 1, 2, 3) * sigma + previous_generated_latent

        return denoise


def test_replay_update_action_coupling_and_restore(tmp_path):
    backend = CosmosBackend.__new__(CosmosBackend)
    backend.model = TinyPolicy()
    backend.device, backend.num_steps, backend.seed, backend.learning_rate = "cpu", 5, 4, 1e-3
    # Use the production adapter dimensions with a single patch in each slot.
    backend.reset()
    initial_weights = {k: v.clone() for k, v in backend.adapter.state_dict().items()}
    x = torch.ones(1, 2048, 9, 1, 1)
    clean, sigma = torch.zeros_like(x), torch.tensor([1.0])
    baseline = backend.model.get_x0_fn_from_batch(
        {}, skip_vae_encoding=True, previous_generated_latent=clean
    )(x, sigma)
    replay = Replay(x, sigma, clean, baseline, {})
    backend._target = lambda *_: (torch.zeros_like(x[:, :, 6:8]), torch.zeros(1, 9))
    backend._actions = lambda y: y[:, :112, 4].reshape(16, 7).detach().numpy()
    result = backend.probe(replay, None)
    assert result["grad_norm"] > 0 and result["action_max_abs_delta"] > 0
    assert all(torch.equal(initial_weights[k], v) for k, v in backend.adapter.state_dict().items())
    assert len(backend.optimizer.state) == 0
    backend.train_step(replay, None)
    assert backend.model.scale.grad is None and backend.model.scale.item() == 0.5
    with pytest.raises(RuntimeError, match="diverged"):
        backend.train_step(replay, None)
    checkpoint = tmp_path / "adapter.pt"
    backend.save(checkpoint)
    after = backend.adapter.up.weight.detach().clone()
    backend.reset(seed=31)
    assert not torch.equal(backend.adapter.down.weight, initial_weights["down.weight"])
    backend.load(checkpoint)
    assert torch.equal(backend.adapter.up.weight, after)
    assert backend.optimizer.state[backend.adapter.up.weight]["step"].item() == 1


def test_cpu_loss_uses_only_future_camera_slots():
    y = torch.ones(1, 16, 9, 2, 2, requires_grad=True)
    loss, metrics = CosmosBackend._errors(y, (torch.zeros_like(y[:, :, 6:8]), torch.ones(1, 9)))
    loss.backward()
    assert metrics == {"loss": 1, "latent_mse": 1, "proprio_mse": 0}
    assert not y.grad[:, :, :6].any() and not y.grad[:, :, 8:].any()
    assert torch.all(y.grad[:, :, 6:8] > 0)


def test_missing_task_never_invokes_online_t5():
    backend = CosmosBackend.__new__(CosmosBackend)
    backend.utils = SimpleNamespace(t5_text_embeddings_cache={})
    with pytest.raises(KeyError, match="cached LIBERO"):
        backend.predict({"proprio": np.zeros(9)}, "missing", 195)


def test_non_strict_upstream_load_requires_complete_network_weights():
    from nndl_research.cosmos.backend import _require_complete_weights

    report = SimpleNamespace(missing_keys=[], incorrect_shapes=[])
    _require_complete_weights(report)
    report.missing_keys = ["x_embedder.proj.1.weight"]
    with pytest.raises(RuntimeError, match="Incomplete LIBERO weights"):
        _require_complete_weights(report)
    report.missing_keys = []
    report.incorrect_shapes = [("blocks.0.weight", (2,), (3,))]
    with pytest.raises(RuntimeError, match="shape mismatches"):
        _require_complete_weights(report)
