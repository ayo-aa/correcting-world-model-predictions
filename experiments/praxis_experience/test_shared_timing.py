"""Timing and evidence checks for the transfer experiment."""
import torch

from learned_response import H, READ, signature
from shared_timing import SharedTiming, lag_match
from learned_response_score import measures


def test_every_age_has_the_same_meaning_in_both_directions():
    commands = torch.arange(1, H + 1, dtype=torch.float32).view(1, H, 1).expand(1, H, 3)
    origin = torch.zeros_like(commands[:, :1])
    series = torch.cat((origin, commands), 1)
    model = SharedTiming()
    for age in range(H + 1):
        sensor = series[:, (torch.tensor(READ) - age).clamp_min(0)]
        z = signature(commands, sensor)
        assert z.reshape(1, 3, H + 1).square().sum(1).argmin(1).item() == age
        logits = torch.full((1, H + 1), -1000.)
        logits[:, age] = 0.
        model.logits = lambda x: logits
        torch.testing.assert_close(model(commands, z), series[:, H-age], rtol=0, atol=0)


def test_analytic_matching_accounts_for_first_command_hold():
    torch.manual_seed(7)
    u = torch.randn(6, H, 3)
    query = torch.randn(6, 8, H, 3)
    for delay in range(H):
        observed = u[:, (torch.tensor(READ)-delay-1).clamp(min=0)]
        torch.testing.assert_close(lag_match(query, u, observed, H-1), query[:, :, H-1-delay])


def test_probe_signature_cannot_use_later_commands():
    u, actual = torch.randn(9, H, 3), torch.randn(9, 3, 3)
    for j, time in enumerate(READ[:2]):
        changed = u.clone()
        changed[:, time:] += 15.
        original = signature(u, actual).reshape(-1, 3, H+1)
        revised = signature(changed, actual).reshape(-1, 3, H+1)
        torch.testing.assert_close(original[:, :j+1], revised[:, :j+1])


def test_shared_model_has_no_access_to_the_hypothesis_index():
    model = SharedTiming()
    m = torch.randn(11, 3, H+1)
    torch.nn.init.normal_(model.scorer[-1].weight)
    perm = torch.randperm(H+1)
    torch.testing.assert_close(model.logits(m[:, :, perm].flatten(1)), model.logits(m.flatten(1))[:, perm])


def test_endpoint_loss_and_regret_include_ties():
    q = torch.zeros(1, 8, H, 3)
    y = torch.zeros(1, 8, 3)
    y[:, 4:, 0] = 4.
    ideal = measures(y, y, q)
    assert ideal[0, 3] == 0
    tie = measures(torch.zeros_like(y), y, q)
    assert tie[0, 0] == tie[0, 3] == 2.


def test_fold_shared_seeds_before_resampling():
    import numpy as np
    from learned_response_score import contrast, seed_blocks
    x = np.arange(16).reshape(8, 2).astype(float)
    x[4:] = -x[:4]
    np.testing.assert_array_equal(seed_blocks(x), np.zeros((4, 2)))
    np.testing.assert_array_equal(contrast(x)["interval_mm"], np.zeros((2, 2)))
