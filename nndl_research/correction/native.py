"""Integration with the eager, single-window encoder in the pinned Praxis source."""

from contextlib import ExitStack, contextmanager
import hashlib
import importlib.util
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.checkpoint import checkpoint

from .adapter import ResidualCorrector

PRAXIS_COMMIT = "2042edf6f5512294f9242636ee1ce235153b96f0"
GRADIENT_PROFILE = "first-call-window-joint-bf16-reference-triton-shared-autograd-v3"
INSERTION = "encoder.post_timestep_modulation.last_noised_chunk"


@contextmanager
def correct_native_encoder(encoder, adapter: ResidualCorrector | None):
    """Use an exclusively owned encoder in an eager, sequential sampling call."""
    if adapter is not None and adapter.down.in_features != encoder.registers.shape[-1]:
        raise ValueError("adapter dimension differs from encoder register dimension")
    original = encoder.forward_chunk_causal_gen
    modulate = encoder._chunk_modulate

    def corrected(text, anchor, clean, noised, timesteps, rope_shifts=(0, 0, 0),
                  ctx=None, paired=False):
        if ctx is not None or paired:
            raise ValueError("use uncached sequential encoder calls")
        calls = 0

        def adjust(flat, t_emb, chunk_tokens):
            nonlocal calls
            tokens = modulate(flat, t_emb, chunk_tokens)
            calls += 1
            if calls == 1:
                if len(chunk_tokens) != timesteps.shape[1] or sum(chunk_tokens) != tokens.shape[1]:
                    raise ValueError("native noised chunks disagree with the token layout")
                if adapter is None:
                    # Preserve every value and use the same frozen downstream kernels.
                    return tokens.requires_grad_(True)
                mask = torch.zeros(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
                mask[:, -chunk_tokens[-1]:] = True
                return adapter(tokens, mask)
            return tokens

        with patch.object(encoder, "_chunk_modulate", adjust):
            result = yield from original(text, anchor, clean, noised, timesteps, rope_shifts, ctx, paired)
        if calls != 1 + int(clean is not None):
            raise RuntimeError("unexpected number of video timestep modulations")
        return result

    with patch.object(encoder, "forward_chunk_causal_gen", corrected):
        yield


def replay_native_latents(policy, adapter, *, text, text_uncond, anchor, cleans,
                          proprio_all, seed, settings):
    """Run the native sampler body with autograd and the full video output enabled."""
    if torch.is_inference_mode_enabled():
        raise RuntimeError("enter replay outside torch.inference_mode()")
    if any(p.requires_grad for p in policy.parameters()):
        raise ValueError("freeze all Praxis parameters before replay")
    tensors = [text, anchor, proprio_all, *cleans]
    if text_uncond is not None:
        tensors.append(text_uncond)
    if any(t.is_inference() for t in tensors):
        raise ValueError("clone the collection tensors outside inference mode before replay")
    sample = type(policy).sample_window_joint.__wrapped__
    with torch.enable_grad(), correct_native_encoder(policy.backbone.encoder, adapter):
        return sample(policy, text, text_uncond, anchor, cleans, proprio_all, seed, settings,
                      ctx_cache=False, overlap_expert=False, pair_cfg=False, skip_last_video=False)


def _checkpoint_residual(forward):
    """Recompute one pinned Wan decoder residual with its original causal inputs."""
    def wrapped(x, caches):
        # Each residual consumes exactly two time caches. The decoder mutates the
        # global cache on every chunk, so backward needs an independent cursor.
        cache_type = type(caches)
        start = caches.index

        def run(value, first, second):
            local = cache_type(2)
            local.items[:] = [first, second]
            result = forward(value, local)
            if local.index != 2:
                raise RuntimeError("Unexpected Praxis residual cache layout")
            return result, *local.items

        result, *updated = checkpoint(run, x, *caches.items[start:start + 2],
                                      use_reentrant=False)
        caches.items[start:start + 2] = updated
        caches.index += 2
        return result
    return wrapped


class _SavedActivations:
    """Preserve decoder boundaries on their original device up to a byte limit."""

    def __init__(self, limit):
        if not isinstance(limit, int) or limit < 0:
            raise ValueError("The decoder retention limit must be nonnegative bytes")
        self.limit = limit
        self.kept = self.offloaded = 0

    def pack(self, tensor):
        size = tensor.numel() * tensor.element_size()
        if size <= self.limit - self.kept:
            # A view into the decoder's time cache may share mutable storage.
            # Copy only the logical tensor and keep no reference to its graph.
            value = tensor.detach().clone(memory_format=torch.contiguous_format)
            self.kept += size
        else:
            value = tensor.detach().to("cpu", copy=True, memory_format=torch.contiguous_format)
            self.offloaded += size
        return tensor.device, value

    @staticmethod
    def unpack(saved):
        device, tensor = saved
        return tensor.to(device)


@contextmanager
def _decoder_memory(vae):
    """Bound the split pilot's video graph while preserving cross-frame gradients."""
    if not getattr(vae, "nndl_checkpoint_decoder", False):
        yield
        return
    from praxis.vae import ResidualBlock

    with ExitStack() as stack:
        for block in vae.decoder.modules():
            if isinstance(block, ResidualBlock):
                stack.enter_context(patch.object(block, "forward", _checkpoint_residual(block.forward)))
        limit = getattr(vae, "nndl_decoder_device_bytes", 0)
        if limit:
            store = _SavedActivations(limit)
            with torch.autograd.graph.saved_tensors_hooks(store.pack, store.unpack):
                yield
            if store.kept or store.offloaded:
                print(f"Decoder tensors: {store.kept} resident bytes, "
                      f"{store.offloaded} bytes sent to CPU", flush=True)
        else:
            with torch.autograd.graph.save_on_cpu(pin_memory=False):
                yield


def decode_native_rgb(vae, latent, cleans, *, action_rows, commands):
    """Return [T,3,H,W] floating RGB in [0,1] on the native command clock."""
    if torch.is_inference_mode_enabled() or any(p.requires_grad for p in vae.parameters()):
        raise ValueError("decode outside inference mode with frozen VAE parameters")
    if vae._decoder_controller is not None:
        raise ValueError("load the VAE using decoder_impl='reference'")
    if not 0 < commands <= action_rows:
        raise ValueError("commands must be positive and within the returned action rows")
    with torch.enable_grad():
        if cleans:
            latent = torch.cat([*(z.to(latent.device) for z in cleans),
                                latent.to(cleans[0].dtype)], dim=2)
        with _decoder_memory(vae):
            unit = type(vae).decode_unit.__wrapped__(vae, latent)
        frames = unit[0].permute(1, 0, 2, 3).float().mul(0.5).add(0.5).clamp(0, 1)
        if frames.shape[0] < action_rows:
            raise ValueError("decoded video has fewer frames than action rows")
        return frames[-action_rows:][:commands]


def capture_gradient_profile(session, history, adapter):
    """Collect through the replay sampler and detach its graph before decoding or execution."""
    if torch.is_inference_mode_enabled():
        raise ValueError("collect outside inference mode using ordinary cached tensors")
    policy = session.pipe.policy
    stock_sample = policy.sample_window_joint
    stock = {}
    def sample(**kwargs):
        settings = dict(kwargs)
        for flag in ("ctx_cache", "overlap_expert", "pair_cfg", "skip_last_video"):
            if settings.pop(flag, False):
                raise ValueError(f"disable {flag} for first-call collection")
        if adapter is None:
            # Compare the untouched serving sampler on identical native operands.
            # no_grad keeps persistent masks usable by later gradient-enabled calls.
            with torch.no_grad():
                latent, action = stock_sample(**kwargs)
                stock.update(latent=latent.detach(), action=action.detach())
        latent, action = replay_native_latents(policy, adapter, **settings)
        return latent.detach(), action.detach()

    with torch.no_grad(), patch.object(policy, "sample_window_joint", sample):
        result = type(session).step.__wrapped__(session, history)
    rows, commands = len(result.action_rows_norm), len(result.commands)
    rgb = decode_native_rgb(session.pipe.vae, result.pred_video_latent.detach().requires_grad_(True),
                            result.inputs["cleans"], action_rows=rows, commands=commands)
    pixels = (rgb.detach() * 255).to(torch.uint8)
    del rgb
    comparison = None
    if stock:
        with torch.no_grad():
            stock_pixels = session.pipe.vae.decode(stock["latent"])[-rows:][:commands]
        delta = (stock_pixels.int() - pixels.int()).abs()
        left, right = delta.chunk(2, dim=-1)
        comparison = dict(reference="unmodified native no-grad sampler, identical first-call operands and sequential settings",
                          latent_max_abs=float((stock["latent"].float() - result.pred_video_latent.float()).abs().max()),
                          action_max_abs=float((stock["action"].float() - result.pred_action_norm.float()).abs().max()),
                          exterior_changed_rgb_values=int(left.count_nonzero()), wrist_changed_rgb_values=int(right.count_nonzero()))
    return result, pixels, comparison


def save_native_fixture(path, session, result):
    """Capture a single source collection call, including sampler inputs and RGB."""
    from dataclasses import asdict
    from praxis import single_arm

    def cpu(t):
        return t.detach().to("cpu", copy=True)

    inputs = result.inputs
    blank = session.pipe.encode_uncond_text() if session.sampler.guided else None
    if result.pred_video_latent is None:
        raise ValueError("collect with skip_last_video=False")
    state = session.state
    poses, grips = single_arm.wire_to_arrays(result.commands)
    command_context = dict(
        depth=result.depth, pose=torch.as_tensor(inputs["pose_now"]).cpu(),
        dims=torch.as_tensor(state.dims).cpu(), fps=state.fps, frame=asdict(state.frame),
        stats={k: torch.as_tensor(v).cpu() for k, v in asdict(state.stats).items()},
        expected_poses=torch.from_numpy(poses), expected_grips=torch.from_numpy(grips),
    )
    backbone = session.pipe.policy.config["backbone"]
    attention = {tower: backbone[tower].get("attention_backend", backbone["attention"].get("backend", "triton"))
                 for tower in ("encoder", "decoder")}
    torch.save(dict(
        praxis_commit=PRAXIS_COMMIT, command_context=command_context, attention_backends=attention,
        text=cpu(inputs["text_embedding"]), text_uncond=None if blank is None else cpu(blank),
        anchor=cpu(inputs["anchor"]), cleans=[cpu(z) for z in inputs["cleans"]],
        proprio_all=cpu(inputs["proprio_all"]), seed=result.seed, settings=asdict(session.sampler),
        action_rows=len(result.action_rows_norm), commands=len(result.commands),
        expected_latent=cpu(result.pred_video_latent), expected_action=cpu(result.pred_action_norm),
        expected_rgb=cpu(session.decode_video(result)),
    ), path)


PINNED_SOURCES = {
    "robot_io": "98980387dad36ae9fcb8a06eede9a4b291c8512b81899bb7ed26c467bb59fddc",
    "sampler": "61cdf1281f7cc0ff5d3c3b6bc0459ba32f9b42f9cfdcfc25c06df10600bff474",
    "layers": "a5c8aaf5f5ac4502d34ab3052b5327642ff227721c01d0c068e4c25514cae64f",
    "model": "ff819ba2e4aab3cd952079534f0a152125a800bbb3744bba79df5e9f7201b5d9",
    "backbone": "e44f88163796a786769c928db0ae8b4cb3bc2dfdbf472a0895e9f8d48f262133",
    "vae": "f4dce4bb05affb99a3e7ce743e2cd861d5eca659eca9faf2ed3710d2a243ce35",
    "pipeline": "227a328657c30c0c8924ac65b5fc4b9ecacfbdd3a3a261a2a04490e6d5bee6c6",
    "action_expert": "2e89ff69cde9a3256eaff135086ed7419620049d4fe956ed17b80cb5d63cfbd6",
    "single_arm": "1d5b29842b80ed829f7ffe924ebefe21c9d7e56ddab24b098cc65326d34b95cb",
}


def verify_native_sources():
    for name, digest in PINNED_SOURCES.items():
        spec = importlib.util.find_spec("praxis." + name)
        if spec is None or spec.origin is None:
            raise RuntimeError(f"cannot locate Praxis module {name}")
        if hashlib.sha256(Path(spec.origin).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Praxis module {name} differs from the pinned study source")

