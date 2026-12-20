"""Matched forecasts with and without recurrence or observed support."""
from __future__ import annotations

import torch
from torch import nn

from physical_gru import PhysicalGRU, RANK
from response_design import HORIZON as H
from train_feedback import parser, train


class PrefixMLP(nn.Module):
    """Shared two-layer MLP on the ordered prefix at each queried tick.

    The future command sequence is available at decision time. Mask later
    rows to match each GRU output's temporal receptive field.
    """
    def __init__(self, inputs, width, hidden):
        super().__init__()
        self.module = nn.Sequential(nn.Linear(H*inputs+width+1, hidden),
                                    nn.GELU(), nn.Linear(hidden, width), nn.Tanh())
        self.register_buffer("keep", torch.ones(H, H).tril()[None, :, :, None])
        self.register_buffer("time", (torch.arange(1, H+1) / H)[None, :, None])

    def forward(self, rows, h0):
        n = len(rows)
        sequence = (rows[:, None, :, :] * self.keep).flatten(2)
        hidden = h0[0, :, None, :].expand(-1, H, -1)
        return self.module(torch.cat((sequence, hidden, self.time.expand(n,-1,-1)), -1)), None


class PhysicalMLP(PhysicalGRU):
    def __init__(self, width=64):
        super().__init__(width)
        if width != 64:
            raise ValueError("The parameter comparison specifies width 64.")
        self.arm = PrefixMLP(17, width, 47)
        self.contact = PrefixMLP(20, width, 45)


class NoFeedback(PhysicalGRU):
    """Retrain the same core without any information from a prior movement."""
    def observe(self, inputs, measured):
        n = len(inputs[0])
        z = inputs[0].new_zeros((n, RANK))
        return z, z


FACTORIES = {"mlp": PhysicalMLP, "empty": NoFeedback, "gru": PhysicalGRU}


if __name__ == "__main__":
    p = parser()
    p.add_argument("--variant", choices=tuple(FACTORIES), required=True)
    args = p.parse_args()
    train(args, factory=FACTORIES[args.variant], variant=args.variant, extra_files=["response_controls.py"])
