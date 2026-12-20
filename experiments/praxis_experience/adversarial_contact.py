"""Adversarial training of the two conditional SurfaceMotion forecasts.

The generator still predicts both paths from the history and candidate alone.
Each discriminator logit uses one hypothesized surface and its path. At decision
time pass combined(generator(x)) and infer the surface probability separately.
A logit measures real versus generated motion. Goal supervision belongs to the
ranking model and never enters these two losses.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.func import functional_call

from contact_model import CONTEXT, PER_OBJECT, STEP, combined, encode, motion_loss
from response_design import HORIZON as H, MAX_OBJECTS as K


class MotionDiscriminator(nn.Module):
    """Deterministic conditional realness logits for low and high friction.

    x holds exactly the six generator inputs returned by contact_model.target.
    paths contains object displacements [batch, 2, H, K, 3] in 50 mm units.
    Both surfaces share all weights. The two evaluations are independent.
    """

    def __init__(self, width=32):
        super().__init__()
        self.context = nn.Linear(CONTEXT + PER_OBJECT, width)
        self.command = nn.Linear(STEP, width, bias=False)
        self.motion = nn.Linear(7, width, bias=False)
        self.readout = nn.Sequential(nn.Linear(H * width, width), nn.SiLU(), nn.Linear(width, 1))
        self.register_buffer("surface", torch.tensor([-1., 1.]).view(1, 2, 1, 1, 1))

    def forward(self, x, paths):
        mask = x[4]
        n = mask.shape[0]
        if paths.shape != (n, 2, H, K, 3):
            raise ValueError("Expected paired object paths [batch, 2, horizon, objects, 3]")
        start, commands, gate, _ = encode(x)
        context = self.context(start).unsqueeze(2) + self.command(commands)
        # The first increment starts from zero displacement at the decision.
        pos = paths.transpose(2, 3).masked_fill(~mask[:, None, :, None, None].bool(), 0.)
        velocity = pos - F.pad(pos[:, :, :, :-1], (0, 0, 1, 0))
        slot = self.surface.expand(n, 2, K, H, 1)
        motion = self.motion(torch.cat((pos, velocity, slot), -1))
        features = F.silu(context[:, None] + motion)
        logits = self.readout(features.flatten(-2)).squeeze(-1)
        # Proximity depends only on the proposed command and initial scene.
        # Keep a small weight on distant objects, including indirect contacts.
        weights = mask * (.05 + gate[:, -1, :, 0])
        return (logits * weights[:, None]).sum(-1) / weights.sum(-1, keepdim=True).clamp_min(1.e-6)


def path_noise(obj, max_mm=.5, generator=None):
    """Draw optional training noise with Euclidean norm at most max_mm per point.

    Draw once for the minibatch and pass the same tensor to both losses. An
    independent generator keeps the sampling stream of the control unchanged.
    """
    if not 0. <= max_mm <= 1.:
        raise ValueError("The perturbation limit must lie between zero and one mm")
    radius = max_mm / (50. * math.sqrt(3.))
    return torch.empty_like(obj).uniform_(-radius, radius, generator=generator)


def _perturb(paths, noise):
    if noise is None:
        return paths
    if noise.shape != paths.shape:
        raise ValueError("The noise tensor must have the same shape as the paths")
    # Also bound externally supplied perturbations to 1 mm in each 3D point.
    delta = noise.detach()
    return paths + delta / (50. * delta.norm(dim=-1, keepdim=True)).clamp_min(1.)


def discriminator_loss(d, x, obj, out, *, noise=None):
    """Balanced logistic loss. Only the discriminator receives this gradient."""
    inputs = tuple(v.detach() for v in x)
    real = _perturb(obj.detach(), noise)
    fake = _perturb(combined(out).detach(), noise)
    return .5 * (F.softplus(-d(inputs, real)).mean() + F.softplus(d(inputs, fake)).mean())


def generator_loss(out, x, obj, touch, d=None, *, adversarial_weight=0.,
                   contrast_weight=1., noise=None):
    """Return total, supervised and unweighted non-saturating generator losses.

    Call after the discriminator step. The supervised control uses weight zero.
    The driver can add a common goal loss to total before backpropagation.
    """
    if not math.isfinite(adversarial_weight) or adversarial_weight < 0.:
        raise ValueError("The adversarial weight must be finite and nonnegative")
    supervised = motion_loss(out, obj.detach(), touch.detach(), x[4].detach(), contrast_weight)
    if adversarial_weight == 0.:
        return supervised, supervised, supervised.new_zeros(())
    if d is None:
        raise ValueError("A positive adversarial weight requires a discriminator")
    # Detach the discriminator parameters while keeping the generated paths
    # in the graph. A second forward uses the current discriminator weights.
    fixed = {k: p.detach() for k, p in d.named_parameters()}
    paths = _perturb(combined(out), noise)
    logits = functional_call(d, fixed, (tuple(v.detach() for v in x), paths))
    adversarial = F.softplus(-logits).mean()
    return supervised + adversarial_weight * adversarial, supervised, adversarial
