"""Residual correction of the current future-video tokens."""

import torch
from torch import Tensor, nn
from .gradient_trace import trace


class ResidualCorrector(nn.Module):
    def __init__(self, feature_dim: int, width: int = 64):
        super().__init__()
        if min(feature_dim, width) < 1:
            raise ValueError("feature_dim and width must be positive")
        self.down = nn.Linear(feature_dim, width)
        self.up = nn.Linear(width, feature_dim)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, tokens: Tensor, future_mask: Tensor) -> Tensor:
        if tokens.ndim != 3 or tokens.shape[-1] != self.down.in_features:
            raise ValueError("expected [batch, tokens, feature_dim]")
        if future_mask.shape != tokens.shape[:2] or future_mask.dtype != torch.bool:
            raise ValueError("expected a boolean [batch, tokens] mask")
        if not tokens.is_floating_point():
            raise TypeError("tokens must be floating point")
        if tokens.device != self.down.weight.device or tokens.device != future_mask.device:
            raise ValueError("tokens, mask and adapter must share a device")
        selected = tokens[future_mask]
        delta = self.up(torch.nn.functional.gelu(self.down(selected.to(self.down.weight.dtype))))
        trace("future_delta", delta)
        corrected = tokens.clone()
        corrected[future_mask] = selected + delta.to(tokens.dtype)
        return corrected
