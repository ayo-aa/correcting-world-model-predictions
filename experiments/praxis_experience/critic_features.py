"""Precompute only measurements, proposals and frozen predictions for each choice."""
from __future__ import annotations

import numpy as np
import torch

from contact_panel import LABELS
from contact_model import combined, SurfaceMotion
from contact_probe import INPUTS, geometry
from grip_value import GripValue, rule_score, CHANNELS

A = len(LABELS)
CONDITIONS = 2
VARIANTS = ("trigger", "direct", "condition", "untrained", "supervised", "supervised_disc",
            "adversarial", "adversarial_disc")


def proposals(x, device):
    data = {k: torch.as_tensor(x[k], dtype=torch.float32, device=device) for k in INPUTS}
    assert data["requested"].shape[1] == A == 6
    data["mask"] = data["mask"].bool()
    seq = [data[k].repeat_interleave(A, dim=0) for k in INPUTS[:-1]]
    return tuple(seq + [data["requested"].flatten(0, 1)])


def check(values, valid, active):
    n, a, c, k, d = values.shape
    assert (a, c, d) == (A, CONDITIONS, CHANNELS)
    assert valid.shape == active.shape == (n, A, k)
    assert torch.isfinite(values).all() and (active <= valid).all() and active.any(-1).all()
    assert (values.masked_select(~valid[:, :, None, :, None]) == 0.).all()


@torch.no_grad()
def build(x, goals, predictors, seed, device="cpu"):
    """Each row contains the six actions with equal forecasts under the two controls."""
    torch.manual_seed(seed)
    xv = proposals(x, device)
    n = len(goals)
    assert len(xv[0]) == n * A
    gx = torch.as_tensor(goals, dtype=torch.float32, device=device).repeat_interleave(A, 0)
    assert (gx[..., 0] <= xv[4]).all()
    model = GripValue().eval()
    trigger = GripValue(trigger_only=True).eval()
    data = {}
    rules = {"geometry": geometry(xv).unsqueeze(-1).expand(-1, -1, 2)}

    def cache(name, features):
        pack = tuple(u.reshape(n, A, *u.shape[1:]).contiguous() for u in features)
        if name != "trigger":
            check(*pack)
        else:
            assert torch.isfinite(pack[0]).all()
        data[name] = pack

    cache("direct", model.features(xv, None, gx))
    # Condition-aware direct control uses the existing discriminator channel.
    # The two labels index predictions. Both predictions are made before feedback.
    raw, valid, active = data["direct"]
    flags = raw.clone()
    signs = raw.new_tensor([-1., 1.])[None, None, :, None]
    flags[..., -1] = signs * valid[:, :, None, :]
    check(flags, valid, active)
    data["condition"] = flags, valid, active
    cache("trigger", trigger.features(xv, None, gx))
    rules["aligned"] = rule_score(xv, None, gx).reshape(n, A, 2)

    torch.manual_seed(seed)
    random_forecaster = SurfaceMotion().to(device).eval()
    for name in ("untrained", "supervised", "adversarial"):
        g, d = (random_forecaster, None) if name == "untrained" else predictors[name]
        # Bound the footprint on older GPUs and on CPU.
        outputs = []
        signals = []
        for ids in torch.arange(n * A, device=device).split(192):
            sample = tuple(t[ids] for t in xv)
            motion = g(sample)
            outputs.append(motion)
            if d is not None:
                signals.append(d(sample, combined(motion)))
        out = tuple(torch.cat(q, 0) for q in zip(*outputs))
        cache(name, model.features(xv, out, gx))
        if d is not None:
            realism = torch.cat(signals)
            cache(name + "_disc", model.features(xv, out, gx, realism))
            rules[name + "_rule"] = rule_score(xv, out, gx).reshape(n, A, 2)
            rules[name + "_realism"] = realism.reshape(n, A, 2)
            torch.testing.assert_close(data[name][0][..., :-1], data[name + "_disc"][0][..., :-1])
    assert set(data) == set(VARIANTS)
    for k in ("trigger", "direct"):
        torch.testing.assert_close(data[k][0][:, :, 0], data[k][0][:, :, 1])
    return data, rules


def subset(pack, idx):
    return tuple(x[idx] for x in pack)


def forward(model, pack):
    return model.score(*(x.flatten(0, 1) for x in pack)).view(-1, A, CONDITIONS)


def measured_hash(records, x, goals):
    """Identify predecision inputs independently of the outcome files."""
    import hashlib
    import json
    h = hashlib.sha256(json.dumps(records, sort_keys=True).encode())
    for key in (*INPUTS, "goals"):
        a = np.asarray(goals if key == "goals" else x[key], dtype="<f4")
        h.update(key.encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()
