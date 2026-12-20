"""One-GPU LIBERO backend for NVlabs/cosmos-policy at 18a2accadf4e7a3531e56754102af5a24d2316da."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import Tensor

from .adapter import FinalCall, FutureTokenAdapter, apply_once, decode_proprio, endpoint_video

_BASE = "hf://nvidia/Cosmos-Predict2-2B-Video2World/"
_UNUSED = {
    _BASE + "model-480p-16fps.pt",
    "hf://nvidia/Cosmos-Policy-ALOHA-Predict2-2B/Cosmos-Policy-ALOHA-Predict2-2B.pt",
}
_POLICY = "Cosmos-Policy-LIBERO-Predict2-2B.pt"


@dataclass(frozen=True)
class Replay:
    noise: Tensor
    sigma: Tensor
    clean: Tensor
    latent: Tensor
    batch: dict


@dataclass(frozen=True)
class Prediction:
    actions: np.ndarray
    future_wrist: np.ndarray
    future_main: np.ndarray
    future_proprio: np.ndarray
    replay: Replay


def _local_file(path: Path) -> str:
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(path)
    return str(path.absolute())


def _require_complete_weights(report):
    # Upstream already excludes optional Transformer Engine FP8 metadata.
    if report.incorrect_shapes or report.missing_keys:
        raise RuntimeError(
            f"Incomplete LIBERO weights, missing={report.missing_keys[:5]}, "
            f"shape mismatches={report.incorrect_shapes[:5]}"
        )


def _load_policy(cfg, tokenizer_path):
    # Hydra registers two unrelated load paths before overriding the policy checkpoint.
    # Keep these URIs inert and resolve the VAE explicitly during registration and loading.
    from cosmos_policy._src.imaginaire import flags
    from cosmos_policy._src.imaginaire.utils import checkpoint_db
    from cosmos_policy._src.predict2.models import text2world_model
    from cosmos_policy.experiments.robot import cosmos_utils

    if flags.SMOKE or flags.INTERNAL:
        raise RuntimeError("Cosmos requires public inference mode with checkpoint loading enabled")
    original = checkpoint_db.get_checkpoint_path

    def offline(checkpoint_uri):
        if checkpoint_uri in _UNUSED:
            return checkpoint_uri
        if checkpoint_uri == _BASE + "tokenizer/tokenizer.pth":
            return tokenizer_path
        if "://" in checkpoint_uri:
            raise ValueError(f"Unexpected remote checkpoint {checkpoint_uri}")
        return original(checkpoint_uri)

    upstream_load = text2world_model.non_strict_load_model
    loaded = []

    def checked_load(network, weights):
        report = upstream_load(network, weights)
        _require_complete_weights(report)
        loaded.append(network)
        return report

    with (
        patch.object(checkpoint_db, "get_checkpoint_path", offline),
        patch.object(text2world_model, "non_strict_load_model", checked_load),
    ):
        model, config = cosmos_utils.get_model(cfg)
    if str(config.checkpoint.load_path) != cfg.ckpt_path or not any(net is model.net for net in loaded):
        raise RuntimeError("Cosmos did not select the specified LIBERO checkpoint")
    net = model.net
    layout = (
        model.config.state_t,
        model.config.min_num_conditional_frames,
        net.model_channels,
        len(net.blocks),
        net.patch_temporal,
        net.patch_spatial,
    )
    if layout != (9, 4, 2048, 28, 1, 2) or net.is_context_parallel_enabled:
        raise RuntimeError(f"Unexpected Cosmos Policy LIBERO configuration {layout}")
    if model.config.use_flowunipc_scheduler:
        raise RuntimeError("The adapter requires the Cosmos Policy EDM sampler")
    return model.eval().requires_grad_(False)


class CosmosBackend:
    """Use the stock action query and differentiate a replay of its final evaluation."""

    def __init__(self, checkpoint_dir, *, num_steps=5, seed=0, learning_rate=1e-4, tokenizer_path=None):
        directory = Path(checkpoint_dir).expanduser().absolute()
        tokenizer = tokenizer_path or os.environ.get("COSMOS_TOKENIZER_PATH")
        tokenizer = Path(tokenizer).expanduser() if tokenizer else directory / "tokenizer/tokenizer.pth"
        vae = _local_file(tokenizer)
        cfg = SimpleNamespace(
            config="cosmos_predict2_2b_480p_libero__inference_only",
            config_file="cosmos_policy/config/config.py",
            ckpt_path=_local_file(directory / _POLICY),
            dataset_stats_path=_local_file(directory / "libero_dataset_statistics.json"),
            t5_text_embeddings_path=_local_file(directory / "libero_t5_embeddings.pkl"),
            suite="libero",
            chunk_size=16,
            use_proprio=True,
            normalize_proprio=True,
            use_third_person_image=True,
            num_third_person_images=1,
            use_wrist_image=True,
            num_wrist_images=1,
            use_variance_scale=False,
            use_jpeg_compression=True,
            trained_with_image_aug=True,
            unnormalize_actions=True,
        )
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Expose one CUDA device for the Cosmos pilot")
        os.environ["DETERMINISTIC"] = "True"
        from cosmos_policy.experiments.robot import cosmos_utils

        self.cfg, self.utils = cfg, cosmos_utils
        self.stats = cosmos_utils.load_dataset_stats(cfg.dataset_stats_path)
        for name, size in (("actions", 7), ("proprio", 9)):
            low, high = (self.stats[f"{name}_{bound}"] for bound in ("min", "max"))
            if (
                low.shape != (size,)
                or high.shape != (size,)
                or not np.isfinite([low, high]).all()
                or np.any(high <= low)
            ):
                raise ValueError(f"Invalid {name} normalization bounds")
        cosmos_utils.t5_text_embeddings_cache.clear()
        cosmos_utils.init_t5_text_embeddings_cache(cfg.t5_text_embeddings_path)
        if not cosmos_utils.t5_text_embeddings_cache:
            raise RuntimeError("The local LIBERO T5 embedding cache failed to load")
        self.model = _load_policy(cfg, vae)
        self.device = next(self.model.net.parameters()).device
        self.seed, self.learning_rate, self.num_steps = seed, learning_rate, num_steps
        self.reset()

    def reset(self, seed=None):
        # Initialize on CPU without changing the simulator's or sampler's random stream.
        self.adapter_seed = self.seed if seed is None else seed
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.adapter_seed)
            self.adapter = FutureTokenAdapter().to(self.device)
        self.optimizer = torch.optim.Adam(self.adapter.parameters(), lr=self.learning_rate)

    def save(self, path):
        torch.save(
            {
                "adapter": self.adapter.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "num_steps": self.num_steps,
            },
            path,
        )

    def load(self, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["num_steps"] != self.num_steps:
            raise ValueError("Checkpoint and backend use different diffusion schedules")
        self.adapter.load_state_dict(state["adapter"], strict=True)
        self.optimizer.load_state_dict(state["optimizer"])

    def prepare_images(self, observation):
        return self.utils.prepare_images_for_model(
            [observation["wrist_image"], observation["primary_image"]], self.cfg
        )

    def predict(self, observation, task, seed, *, corrected=False):
        if task not in self.utils.t5_text_embeddings_cache:
            raise KeyError(f"Missing cached LIBERO instruction {task!r}")
        proprio = np.asarray(observation["proprio"])
        if proprio.shape != (9,) or not np.isfinite(proprio).all():
            raise ValueError("Expected nine finite LIBERO state entries")
        capture = FinalCall(
            self.num_steps, self.model.net.x_embedder, self.adapter if corrected else None
        )
        with capture.capture(self.model.sampler):
            result = self.utils.get_action(
                self.cfg,
                self.model,
                self.stats,
                observation,
                task,
                seed=seed,
                randomize_seed=False,
                num_denoising_steps_action=self.num_steps,
                generate_future_state_and_value_in_parallel=True,
            )
        indices = result["latent_indices"]
        slots = tuple(
            indices[key]
            for key in (
                "action_latent_idx",
                "future_proprio_latent_idx",
                "future_wrist_image_latent_idx",
                "future_image_latent_idx",
                "value_latent_idx",
            )
        )
        if slots != (4, 5, 6, 7, 8):
            raise RuntimeError(f"Unexpected LIBERO slots {slots}")
        # Clone outside the upstream inference context so backward can save these inputs.
        with torch.inference_mode(False):
            batch = {
                k: v.detach().clone() if torch.is_tensor(v) else v
                for k, v in result["data_batch"].items()
            }
            replay = Replay(
                capture.noise,
                capture.sigma,
                result["orig_clean_latent_frames"].detach().clone(),
                result["generated_latent"].detach().clone(),
                batch,
            )
        if replay.latent.shape != (1, 16, 9, 28, 28) or not torch.isfinite(replay.latent).all():
            raise RuntimeError("Invalid LIBERO latent sample")
        images = result["future_image_predictions"]
        actions = np.asarray(result["actions"])
        if actions.shape != (16, 7) or not np.isfinite(actions).all():
            raise RuntimeError("Invalid action chunk")
        low, high = self.stats["proprio_min"], self.stats["proprio_max"]
        future = low + (decode_proprio(replay.latent)[0].cpu().numpy() + 1) * 0.5 * (high - low)
        return Prediction(actions, images["future_wrist_image"], images["future_image"], future, replay)

    def _denoise(self, replay):
        # Rebuild upstream conditioning using the original VAE output and the same mask.
        # The solver prefix stays detached from the graph.
        with torch.no_grad():
            denoise = self.model.get_x0_fn_from_batch(
                dict(replay.batch),
                skip_vae_encoding=True,
                previous_generated_latent=replay.clean,
            )
        with apply_once(self.model.net.x_embedder, self.adapter):
            return denoise(replay.noise, replay.sigma)

    @torch.no_grad()
    def _target(self, replay, observation):
        cameras = torch.as_tensor(np.ascontiguousarray(self.prepare_images(observation)))
        video = endpoint_video(replay.batch["video"], cameras)
        # model.encode includes sigma_data scaling. The training dataset repeats each view
        # four times after the current state, blank action, and blank proprio placeholders.
        target = self.model.encode(video)[:, :, 6:8].float().contiguous()
        state = self.utils.rescale_proprio(np.asarray(observation["proprio"]), self.stats)
        if state.shape != (9,) or not np.isfinite(state).all():
            raise ValueError("Invalid endpoint proprioception")
        return target, torch.as_tensor(state, dtype=torch.float32, device=target.device)[None]

    @staticmethod
    def _errors(latent, target):
        images, proprio = target
        if latent[:, :, 6:8].shape != images.shape:
            raise ValueError("Mismatched endpoint camera latents")
        mse = torch.nn.functional.mse_loss
        loss = mse(latent[:, :, 6:8].float(), images)
        state_error = mse(decode_proprio(latent.detach()), proprio)
        if not torch.isfinite(loss) or not torch.isfinite(state_error):
            raise FloatingPointError("Nonfinite endpoint error")
        return loss, {"loss": loss.item(), "latent_mse": loss.item(), "proprio_mse": state_error.item()}

    @torch.no_grad()
    def evaluate(self, replay, endpoint_observation):
        """Score the sample that generated the executed actions."""
        return self._errors(replay.latent, self._target(replay, endpoint_observation))[1]

    def _frozen_versions(self):
        # The VAE sits inside a plain Python tokenizer wrapper outside model.parameters().
        params = tuple(self.model.parameters()) + tuple(self.model.tokenizer.model.model.parameters())
        if any(p.requires_grad or p.grad is not None for p in params):
            raise RuntimeError("A pretrained parameter participates in optimization")
        return tuple((id(p), p._version) for p in params)

    @torch.no_grad()
    def _check_replay(self, actual, expected, message):
        if torch.equal(actual, expected):
            return
        if actual.shape != expected.shape:
            raise RuntimeError(f"{message}. Expected {tuple(expected.shape)}, got {tuple(actual.shape)}")
        delta = (actual.float() - expected.float()).abs()
        by_slot = delta.amax(dim=(0, 1, 3, 4)).tolist()
        command_delta = np.abs(self._actions(actual) - self._actions(expected)).max()
        raise RuntimeError(
            f"{message}. Maximum absolute latent difference {delta.max().item()}, "
            f"maximum by slot {by_slot}, maximum command difference {command_delta}, "
            f"nonfinite values {int((~torch.isfinite(delta)).sum())}"
        )

    @torch.enable_grad()
    def train_step(self, replay, endpoint_observation):
        if torch.is_inference_mode_enabled():
            raise RuntimeError("Call train_step outside torch.inference_mode()")
        frozen = self._frozen_versions()
        self.optimizer.zero_grad(set_to_none=True)
        target = self._target(replay, endpoint_observation)
        latent = self._denoise(replay)
        self._check_replay(latent.detach(), replay.latent,
                           "The gradient replay diverged from the executed prediction")
        loss, metrics = self._errors(latent, target)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            self.adapter.parameters(), float("inf"), error_if_nonfinite=True
        )
        if norm.item() == 0:
            raise RuntimeError("The future camera loss produced zero adapter gradient")
        self.optimizer.step()
        if self._frozen_versions() != frozen:
            raise RuntimeError("A pretrained parameter changed during the adapter step")
        return {**metrics, "grad_norm": norm.item()}

    def _actions(self, latent):
        indices = torch.full((1,), 4, device=latent.device, dtype=torch.long)
        chunk = self.utils.extract_action_chunk_from_latent_sequence(latent, (16, 7), indices)
        return self.utils.unnormalize_actions(chunk.float().cpu().numpy(), self.stats)

    def probe(self, replay, endpoint_observation):
        """Verify exact parity and measure action changes after a reversible update."""
        original = self.adapter, self.optimizer
        try:
            self.reset(seed=self.adapter_seed)
            with torch.no_grad():
                before = self._denoise(replay)
                self._check_replay(before, replay.latent,
                                   "The zero adapter failed to reproduce the sampled latent")
            metrics = self.train_step(replay, endpoint_observation)
            with torch.no_grad():
                updated = self._denoise(replay)
                change = np.abs(self._actions(updated) - self._actions(before)).max()
                if not np.isfinite(change) or change <= 0:
                    raise RuntimeError("The update did not change any finite decoded action")
                delta = self.adapter.up.weight.norm().item()
                if not np.isfinite(delta) or delta <= 0:
                    raise RuntimeError("The adapter output weights failed to update")
            return {
                **metrics,
                "action_max_abs_delta": float(change),
                "up_weight_norm": delta,
                "zero_replay_max_abs_delta": (before - replay.latent).abs().max().item(),
                "frozen_base": 1.0,
            }
        finally:
            self.adapter, self.optimizer = original
