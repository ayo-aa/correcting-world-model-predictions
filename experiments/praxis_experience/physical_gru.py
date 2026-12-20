"""Ordered action prediction with separate arm and surface estimates.

The neural prediction is affine in each four-vector conditional on its
features. The arm features see a first pass of nominal interaction, delayed
one frame. Measured pinch motion is used only to interpret an executed
support movement. A query predicts the pinch path before predicting contact.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from response_design import HISTORY, HORIZON as H, MAX_OBJECTS as K

RANK = 4


def update(basis, residual, weight, noise=.10):
    """Prior N(0,I), diagonal working covariance, 4 time samples per signal.

    Working variances are fixed regularizers. The result has a Gaussian
    interpretation conditional on independent noise at the retained samples.
    Correlation and model error limit any interpretation of the covariance.
    """
    n = basis.shape[0]
    b = basis[:, 2::3].reshape(n, -1, RANK)
    error = residual[:, 2::3].reshape(n, -1, 1)
    wt = weight.expand_as(residual)[:, 2::3].reshape(n, -1, 1)
    scaled = wt / (noise ** 2)
    lhs = b.transpose(1, 2) @ (b * scaled)
    rhs = b.transpose(1, 2) @ (error * scaled)
    unit = torch.eye(RANK, dtype=b.dtype, device=b.device).expand_as(lhs)
    # solve_ex avoids an unnecessary CUDA synchronization inside the training loop.
    solution, _ = torch.linalg.solve_ex(lhs + unit, torch.cat((rhs, unit), -1))
    return solution[..., 0], solution[..., 1:]


def apply_code(b, z):
    return (b * z.view(len(z), *([1]*(b.ndim - 2)), RANK)).sum(-1)


def expand_memory(memory, n=4):
    return tuple(v.repeat_interleave(n, dim=0) for v in memory)


def features(x):
    past, hand, obj, size, mask, u = x
    h0 = hand[:, -1:, :]
    pinch = h0[..., 4:7]
    p0 = obj[:, -1]
    relative = (p0 - pinch) * 20.
    # All relative contact geometry uses world-frame robot pinch and object
    # centers. Command deltas stay in the policy frame with zero calibration yaw.
    def command(v):
        return torch.cat(((v[..., :3]-h0[..., :3])*20., v[..., 3:12],
                          v[..., 12:13]-h0[..., 3:4]), -1)
    observed = torch.cat(((hand[:, 1:, :3] - h0[..., :3])*20.,
                          hand[:, 1:, 3:4]-h0[..., 3:4],
                          (hand[:, 1:, 4:7]-pinch)*20., hand[:, 1:, 7:]), -1)
    context = torch.cat((command(past), observed), -1).flatten(1)
    neighbor = (p0[:, None] - p0[:, :, None]) * 20.
    distance = neighbor.square().sum(-1)
    exclude_self = 1.-torch.eye(K, device=p0.device)
    pair_weights = torch.exp(-.5*distance)*mask[:, None]*exclude_self
    neighbors = (neighbor*pair_weights[..., None]).sum(2)
    velocity = (obj[:, -1] - obj[:, -2])*20.
    rel = torch.cat((relative.clamp(-4., 4.), (p0[..., 2:3]*20.).clamp(-3., 5.),
                     size*20., velocity, neighbors, pair_weights.sum(2, keepdim=True),
                     h0[..., 3:4].expand(-1, K, -1)), -1)
    near = torch.exp(-.35*relative.square().sum(-1)) * mask
    obs = torch.cat((context, h0[:, 0, 3:], (rel*near[..., None]).sum(1)), -1)
    # Every admissible command is specified at the planning instant.
    return obs, rel, relative, command(u), near


class PhysicalGRU(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.width = width
        self.arm_init = nn.Sequential(nn.Linear(HISTORY*24 + 8 + 15, width), nn.Tanh())
        self.arm = nn.GRU(13+4, width, batch_first=True)
        self.arm_out = nn.Linear(width, 4+4*RANK)
        self.contact_init = nn.Sequential(nn.Linear(15, width), nn.Tanh())
        self.contact = nn.GRU(4+3+3+1+9, width, batch_first=True)
        # Nominal object displacement, carry coefficient, displacement basis,
        # and four contact event logits with their own conditional dependence.
        self.contact_out = nn.Linear(width, 3+1+3*RANK+4+4*RANK)
        with torch.no_grad():
            self.contact_out.bias[1+3+3*RANK:1+3+3*RANK+4].copy_(torch.tensor([-1.,-3.,-1.,-3.]))

    def arm_terms(self, context, cmd, reaction):
        h0 = self.arm_init(context).unsqueeze(0).contiguous()
        s, _ = self.arm(torch.cat((cmd, reaction), -1), h0)
        logits = self.arm_out(s)
        anchor = torch.cat((cmd[..., :3], .6 * cmd[..., 12:13]), -1)
        nominal = anchor + logits[..., :4]
        b = .5*logits[..., 4:].reshape(*nominal.shape, RANK)
        return nominal, b

    def contact_terms(self, rel, relative, cmd, hand, mask):
        n = len(hand)
        start = self.contact_init(rel).reshape(1, n*K, self.width).contiguous()
        d = relative[:, :, None, :] - hand[:, None, :, :3]
        proximity = torch.exp(-.45*d.square().sum(-1, keepdim=True)) * mask[:, :, None, None]
        delta = hand[..., :3] - F.pad(hand[:, :-1, :3], (0, 0, 1, 0))
        motion = torch.cat((hand, delta, cmd[..., 3:12]), -1)[:, None].expand(-1, K, -1, -1)
        x = torch.cat((motion, d.clamp(-4., 4.), proximity), -1).reshape(n*K, H, -1)
        s, _ = self.contact(x, start)
        logits = self.contact_out(s).reshape(n, K, H, -1).transpose(1, 2)
        # Contact that occurred earlier in the chunk can carry an object far
        # from its starting position. Only mask objects never approached.
        start_near = torch.exp(-.45*relative.square().sum(-1)) * mask
        gate = torch.maximum(proximity.cummax(2).values, start_near[:, :, None, None])
        gate = gate.transpose(1, 2)
        base = gate*(logits[..., :3] + torch.sigmoid(logits[..., 3:4])*hand[:, :, None, :3])
        b = .5*gate.unsqueeze(-1)*logits[..., 4:16].reshape(n, H, K, 3, RANK)
        events = logits[..., 16:20]
        event_b = logits[..., 20:].reshape(n, H, K, 4, RANK)
        return base, b, events, event_b, gate

    def arm_response(self, f, mask):
        context, rel, relative, cmd, _ = f
        # A predicted interaction can influence the next hand tick. Use a
        # nominal pass so the final arm correction remains affine in z_arm.
        first, _ = self.arm_terms(context, cmd, torch.zeros_like(cmd[..., :4]))
        x, _, e, _, g = self.contact_terms(rel, relative, cmd, first, mask)
        feedback = torch.cat((x, e[..., :1].sigmoid()*g), -1).sum(2)
        return self.arm_terms(context, cmd, F.pad(feedback[:, :-1], (0, 0, 1, 0)))

    def observe(self, inputs, measured):
        hand, obj = measured
        f = features(inputs)
        mask = inputs[4]
        base, basis = self.arm_response(f, mask)
        a, var_a = update(basis, hand-base, torch.ones_like(hand))
        _, rel, relative, cmd, _ = f
        mean, b, _, _, g = self.contact_terms(rel, relative, cmd, hand, mask)
        c, var_c = update(b, obj-mean, g)
        return a, c, var_a, var_c

    def forward(self, inputs, memory):
        f = features(inputs)
        mask = inputs[4]
        base, b = self.arm_response(f, mask)
        hand = base + apply_code(b, memory[0])
        _, rel, relative, cmd, _ = f
        x, bx, event, be, _ = self.contact_terms(rel, relative, cmd, hand, mask)
        return hand, x+apply_code(bx, memory[1]), event+apply_code(be, memory[1])


def losses(prediction, targets, mask):
    hand, obj, logits = prediction
    ref, observed, events = targets
    def dist(d):
        return torch.sqrt(d.square().sum(-1)+.0004) - .02
    arm = dist(hand - ref).mean()
    use = mask[:, None, :]
    norm = use.sum()*H
    absolute = (dist(obj-observed)*use).sum()/norm
    error = (obj-observed).reshape(-1, 4, H, K, 3)
    action_delta = error[:, :, None]-error[:, None, :]
    effect = (dist(action_delta)*use[::4, None, None]).sum()/(norm*3)
    event = (F.binary_cross_entropy_with_logits(logits, events, reduction="none")
             .mean(-1)*use).sum()/norm
    return arm, absolute, effect, event


def objective(values):
    arm, obj, effect, event = values
    return .5*arm + obj + effect + .2*event
