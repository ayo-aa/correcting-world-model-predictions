"""Isolate one mechanism at a time without changing the training loss.

Each unordered pair differs in delay OR grip friction. The full set
weights the two mechanisms equally. Choose a common support and query,
then score separate one-support updates without exposing the pairing.
"""
from __future__ import annotations

import numpy as np
import torch
from physical_gru import PhysicalGRU
from response_design import FIT, WORLDS
from train_feedback import train_samples, train, parser

PAIRS = tuple((i,j) for i in FIT for j in FIT if i < j
              and sum(x != y for x,y in zip(WORLDS[i], WORLDS[j], strict=True)) == 1)


def balanced_samples(bank, seed, steps, batch):
    q, s, _, a = train_samples(bank, seed, steps, batch)
    rng = np.random.default_rng(seed+7999)
    draws = rng.integers(len(PAIRS), size=(steps,batch))
    crossed = np.array(PAIRS)[draws]
    return q, s, bank.idx(crossed[...,0]), a, bank.idx(crossed[...,1])


class KnownDelay(PhysicalGRU):
    """Privileged diagnostic. Both heads see the correct lag through the arm forecast."""
    give_pad = False

    def privileged_memory(self, setting):
        factors = torch.as_tensor(WORLDS, dtype=torch.float32, device=setting.device)[setting]
        lag = factors[:, 0]/2.-1.
        scaled = (factors[:, 1]-1.)/.65
        arm = torch.stack([lag, lag.square(), lag*0., lag*0.], -1)
        pad = torch.stack([scaled, scaled.square(), scaled*0., scaled*0.], -1)
        return arm, pad if self.give_pad else torch.zeros_like(pad)


class KnownBoth(KnownDelay):
    give_pad = True


FACTORIES = {"balanced": PhysicalGRU, "known_delay": KnownDelay, "known_both": KnownBoth}


if __name__ == "__main__":
    p = parser()
    p.add_argument("--variant", choices=tuple(FACTORIES), required=True)
    args = p.parse_args()
    train(args, factory=FACTORIES[args.variant], variant=args.variant,
          extra_files=["balanced_response.py"], sampler=balanced_samples)
