"""Score a proposed grip under both pad conditions before execution.

Each goal row starts with a target flag and the reference position minus
the current object position (dx, dy, dz). Horizontal and vertical tolerances
follow, then a direction and a release flag. Inputs specify distances in
metres. A positive direction requests approach, a negative direction requests
exit and zero requests a minimum height.
All internal distances use the 50 mm unit of SurfaceMotion.
"""
from __future__ import annotations

import torch
from torch import nn

from response_design import HORIZON as H


TRIGGER = 2
DIRECT = 14 + 7 + H
FORECAST = 16
CHANNELS = TRIGGER + DIRECT + FORECAST + 1
NEAR = .03 * 20.  # The contact probe uses a 30 mm proximity scale.
THIRD = H // 3


def _gap(goal, path):
    """Compute distance to the region that satisfies both spatial tolerances."""
    residual = 20. * goal[..., 1:4] - path
    direction = goal[..., 6]
    radius = residual[..., :2].norm(dim=-1)
    xy = direction * (radius - 20. * goal[..., 4])
    z = torch.where(direction == 0., residual[..., 2], residual[..., 2].abs())
    error = torch.stack((xy, z - 20. * goal[..., 5]), dim=-1)
    return error.clamp_min(0.).norm(dim=-1)


def _weights(distance, active):
    # Prefer nearby targets when the goal refers to several objects.
    w = torch.exp(-.5 * distance.clamp_max(4.).square()) * active
    return w / w.sum(-1, keepdim=True).clamp_min(1.e-6)


def _path_features(out, goal, offset, closure):
    """Summarize each conditional forecast before pooling across objects."""
    center, delta, logits = out
    if (center.shape != offset.shape or delta.shape != center.shape
            or logits.shape != (len(center), 2, H, center.shape[2])):
        raise ValueError("Align the two SurfaceMotion forecasts with each proposal.")
    path = torch.stack((center - .5 * delta, center + .5 * delta), dim=1)
    contact = logits.sigmoid()
    distance = (offset[:, None] + path).norm(dim=-1)
    near = torch.exp(-.5 * (distance / NEAR).square())
    quality = contact * near * closure[:, None, :, None]
    lift = path[..., 2]
    g = goal[:, None, None]
    gap = _gap(g, path)
    progress = _gap(g, 0.) - gap

    def tail(v):
        return v[:, :, -THIRD:].mean(2)

    free = (1. - contact) * (gap == 0.)
    features = torch.stack((
        lift.amax(2), lift[:, :, -1], lift.mean(2), path[:, :, -1].norm(dim=-1),
        distance.amin(2), distance[:, :, -1], contact.mean(2), contact.amax(2),
        tail(contact), quality.mean(2), quality.amax(2), tail(quality),
        progress[:, :, -1], progress.amax(2), tail(progress), tail(free),
    ), dim=-1)

    # A grasp earns up to 25 mm of credit. At a release goal the credit
    # follows the probability of separation once the object reaches the goal.
    releasing = (g[..., 7] > .5) & (gap == 0.)
    readiness = torch.where(releasing, free, quality)
    # Give transport tasks additional credit for lifting while holding.
    carry = (g[..., 6] != 0.) * lift.clamp_min(0.) * quality
    rule = progress[:, :, -1] + .5 * tail(readiness + carry)
    return features, rule


def _encode(x, out, goal, realism, trigger_only):
    _, hand, obj, size, mask, u = x
    n, k = mask.shape
    if u.shape != (n, H, 13) or goal.shape != (n, k, 8):
        raise ValueError("Supply one command per proposal and one goal row per object.")
    valid = mask.bool()
    h = hand[:, -1]
    relative = 20. * (obj[:, -1] - h[:, None, 4:7])
    distance = relative.norm(dim=-1)
    closure = u[..., 12]
    peak = closure.amax(1) - h[:, 3]
    if trigger_only:
        nearest = distance.masked_fill(~valid, torch.inf).amin(1)
        values = u.new_zeros(n, 2, k, CHANNELS)
        values[..., 0] = nearest[:, None, None].clamp_max(4.)
        values[..., 1] = peak[:, None, None]
        return (values, valid, valid), None

    goal = goal.to(u)
    active = valid & (goal[..., 0] > .5)
    wrist = 20. * (u[..., :3] - h[:, None, :3])
    offset = relative[:, None] - wrist[:, :, None]
    separation = offset.norm(dim=-1)
    aligned = closure[..., None] * torch.exp(-.5 * (separation / NEAR).square())
    # Every proposed closure is available at the decision. Retain its timing.
    fields = (
        distance, peak[:, None],
        h[:, 3:4], relative[..., :2].norm(dim=-1), relative[..., 2],
        size[..., :2].mean(-1) * 20., size[..., 2] * 20.,
        separation.amin(1), separation[:, -1], wrist[..., 2].amin(1, keepdim=True),
        wrist[:, -1, 2:3], closure.mean(1, keepdim=True),
        closure[:, :THIRD].mean(1, keepdim=True), closure[:, -THIRD:].mean(1, keepdim=True),
        aligned.mean(1), aligned.amax(1),
        goal[..., 0], goal[..., 1:3].norm(dim=-1) * 20., goal[..., 3] * 20.,
        goal[..., 4] * 20., goal[..., 5] * 20., goal[..., 6], goal[..., 7],
    )
    direct = torch.stack(torch.broadcast_tensors(*fields), dim=-1)
    direct = torch.cat((direct, closure[:, None].expand(-1, k, -1)), dim=-1)
    direct = direct[:, None].expand(-1, 2, -1, -1)
    if out is None:
        prediction = u.new_zeros(n, 2, k, FORECAST)
        realism = None
        rule = aligned.mean(1)[:, None].expand(-1, 2, -1)
    else:
        prediction, rule = _path_features(out, goal, offset, closure)
    if realism is None:
        realism = u.new_zeros(n, 2)
    elif realism.shape != (n, 2):
        raise ValueError("Supply one realism logit for each proposal and condition.")
    evidence = (.5 * realism.to(u)).tanh()[:, :, None, None].expand(-1, -1, k, -1)
    values = torch.cat((direct, prediction, evidence), dim=-1).clamp(-4., 4.)
    values = values.masked_fill(~valid[:, None, :, None], 0.)
    return (values, valid, active), rule


def rule_score(x, out, goal):
    """Combine progress and contact credit, weighting targets by initial proximity.

    With no forecast the rule averages proposed closure near each target.
    """
    (values, _, active), rule = _encode(x, out, goal, None, False)
    weight = _weights(values[:, 0, :, 0], active)
    return (rule.masked_fill(~active[:, None], 0.) * weight[:, None]).sum(-1)


class GripValue(nn.Module):
    """Share one value function across objects, grip proposals and pad conditions.

    Pass out=None to use current geometry, goals and planned commands alone.
    The trigger control uses only nearest distance and peak closure change.
    Both controls disable the realism channel and share the full architecture.
    """

    def __init__(self, trigger_only=False):
        super().__init__()
        self.trigger_only = trigger_only
        self.object_net = nn.Sequential(
            nn.Linear(CHANNELS, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU())
        self.value = nn.Sequential(nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1))

    def features(self, x, out, goal, realism=None):
        """Return fixed inputs that can be cached when the predictors are frozen."""
        return _encode(x, out, goal, realism, self.trigger_only)[0]

    def score(self, values, valid, active):
        """Pool the target evidence and the strongest responses across valid objects."""
        encoded = self.object_net(values)
        weights = _weights(values[:, 0, :, 0], active)
        targets = (encoded * weights[:, None, :, None]).sum(2)
        strongest = encoded.masked_fill(~valid[:, None, :, None], -torch.inf).amax(2)
        strongest = strongest.masked_fill(~valid.any(1)[:, None, None], 0.)
        return self.value(torch.cat((targets, strongest), dim=-1)).squeeze(-1)

    def forward(self, x, out, goal, realism=None):
        """Return one pair of low and high friction success logits per proposal."""
        return self.score(*self.features(x, out, goal, realism))
