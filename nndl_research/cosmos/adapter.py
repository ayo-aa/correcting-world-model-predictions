"""A shared residual for the two future camera slots of Cosmos Policy LIBERO."""

from contextlib import contextmanager

import torch
from torch import Tensor, nn


class FutureTokenAdapter(nn.Module):
    """Map both sets of image patches through the same zero-initialized residual."""

    def __init__(self, width: int = 2048, hidden: int = 64):
        super().__init__()
        self.down = nn.Linear(width, hidden)
        self.up = nn.Linear(hidden, width)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, tokens: Tensor) -> Tensor:
        # The pretrained DiT embeds B,T,H,W,D. Slots 6 and 7 are wrist and main.
        if tokens.ndim != 5 or tokens.shape[1] != 9 or tokens.shape[-1] != self.down.in_features:
            raise ValueError(f"Unexpected LIBERO patch layout {tuple(tokens.shape)}")
        future = tokens[:, 6:8]
        residual = self.up(torch.nn.functional.gelu(self.down(future.float())))
        corrected = (future.float() + residual).to(tokens.dtype)
        return torch.cat((tokens[:, :6], corrected, tokens[:, 8:]), dim=1)


@contextmanager
def apply_once(embedder: nn.Module, adapter: FutureTokenAdapter):
    """Scope a single patch correction to one conditional denoiser evaluation."""
    hits = 0

    def intervene(module, args, tokens):
        nonlocal hits
        hits += 1
        if hits != 1:
            raise RuntimeError("Expected one patch embedding per final denoiser call")
        return adapter(tokens)

    handle = embedder.register_forward_hook(intervene)
    try:
        yield
        if hits != 1:
            raise RuntimeError("The final denoiser skipped the patch embedding")
    finally:
        handle.remove()


class FinalCall:
    """Observe the stock solver and optionally correct only its final clean prediction."""

    def __init__(self, steps: int, embedder: nn.Module, adapter: FutureTokenAdapter | None):
        if steps != 1 and steps < 3:
            # Upstream subtracts one solver step and special-cases a remaining count of one.
            raise ValueError("Use one or at least three Cosmos denoising steps")
        self.steps = steps
        self.embedder = embedder
        self.adapter = adapter
        self.calls = 0

    def _observe(self, module, args):
        denoise, initial = args

        def wrapped(noise, sigma):
            self.calls += 1
            if self.calls != self.steps:
                return denoise(noise, sigma)
            # get_action runs in inference_mode. Autograd needs ordinary detached tensors.
            with torch.inference_mode(False):
                self.noise = noise.detach().clone()
                self.sigma = sigma.detach().clone()
            if self.adapter is None:
                return denoise(noise, sigma)
            with apply_once(self.embedder, self.adapter):
                return denoise(noise, sigma)

        return wrapped, initial

    @contextmanager
    def capture(self, sampler: nn.Module):
        handle = sampler.register_forward_pre_hook(self._observe)
        try:
            yield
            if self.calls != self.steps:
                raise RuntimeError(f"Expected {self.steps} denoiser calls, observed {self.calls}")
        finally:
            handle.remove()


def decode_proprio(latent: Tensor) -> Tensor:
    """Average complete repeats of the nine normalized state entries in slot 5."""
    flat = latent[:, :, 5].float().flatten(1)
    complete = flat.shape[1] // 9
    if complete == 0:
        raise ValueError("The future state slot needs nine entries")
    return flat[:, : complete * 9].reshape(len(flat), complete, 9).mean(1)


def endpoint_video(video: Tensor, cameras: Tensor) -> Tensor:
    """Replace the two future placeholders while preserving the causal VAE context."""
    if video.ndim != 5 or video.shape[:3] != (1, 3, 33) or not video.is_floating_point():
        raise ValueError("Expected a normalized single 33-frame video")
    if cameras.shape != (2, *video.shape[-2:], 3) or cameras.dtype != torch.uint8:
        raise ValueError("Expected wrist and main uint8 endpoint images in HWC order")
    target = video.detach().clone()
    images = cameras.to(video).permute(3, 0, 1, 2) / 127.5 - 1.0
    target[0, :, 21:29] = images.repeat_interleave(4, dim=1)
    return target
