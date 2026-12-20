"""Check conditioning, information boundaries, and both optimizer steps."""

import copy

import pytest
import torch
from torch.nn import functional as F

from adversarial_contact import (MotionDiscriminator, discriminator_loss, generator_loss,
                                 path_noise)
from contact_model import SurfaceMotion, combined, motion_loss, target
from response_design import HISTORY, HORIZON as H, MAX_OBJECTS as K


@pytest.fixture
def case():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(634)
        n = 3
        mask = torch.arange(K)[None] < torch.tensor([[2], [1], [K]])
        a = dict(
            past=torch.randn(n, HISTORY, 13) * .05,
            prior_hand=torch.randn(n, HISTORY + 1, 11) * .02,
            prior_obj=torch.randn(n, HISTORY + 1, K, 3) * .02,
            size=torch.full((n, K, 3), .02),
            mask=mask.float(),
            requested=torch.randn(n, 6, H, 13) * .05,
            hand=torch.randn(n, 3, 6, H, 11),
            obj=torch.randn(n, 3, 6, H, K, 3) * .03,
            touch=torch.randint(2, (n, 3, 6, H, K)),
        )
        ids = torch.arange(n)
        x, _, obj, touch = target(a, ids, ids)
        yield a, x, obj, touch, SurfaceMotion(width=16), MotionDiscriminator(width=12)


def test_deterministic_scores_and_physics_slots(case):
    _, x, obj, _, _, d = case
    y = d(x, obj)
    assert y.shape == (len(obj), 2)
    torch.testing.assert_close(y, d.eval()(x, obj), rtol=0., atol=0.)
    # A high-friction path cannot influence a low-friction prediction.
    high_only = obj.clone()
    high_only[:, 1] += .25
    score = d(x, high_only)
    torch.testing.assert_close(score[:, 0], y[:, 0], rtol=0., atol=0.)
    assert not torch.allclose(score[:, 1], y[:, 1])
    same = d(x, obj[:, :1].expand_as(obj))
    assert not torch.allclose(same[:, 0], same[:, 1])
    # Holding outcomes fixed, both the request and the measured past matter.
    assert not torch.allclose(y, d((*x[:-1], x[-1] + .05), obj))
    assert not torch.allclose(y, d((x[0] + .05, *x[1:]), obj))


def test_padding_and_permutation(case):
    _, x, obj, _, _, d = case
    obj.requires_grad_()
    y = d(x, obj)
    padded = ~x[4][:, None, None, :, None].bool().expand_as(obj)
    torch.testing.assert_close(d(x, obj.masked_fill(padded, 500.)), y)
    grad, = torch.autograd.grad(y.sum(), obj)
    assert torch.count_nonzero(grad[padded]) == 0
    assert torch.count_nonzero(grad[~padded]) > 0
    perm = torch.arange(K - 1, -1, -1)
    past, hand, pos, size, mask, u = x
    shuffled = past, hand, pos[:, :, perm], size[:, perm], mask[:, perm], u
    torch.testing.assert_close(y, d(shuffled, obj[:, :, :, perm]))


def test_decision_features_ignore_future_labels(case):
    bank, x, obj, _, g, d = case
    prediction = g(x)
    logits = d(x, combined(prediction))
    bank["hand"].fill_(float("nan"))
    bank["obj"].fill_(float("nan"))
    bank["touch"].fill_(1)
    bank["flags"] = torch.ones(len(obj))
    ix = torch.arange(len(obj))
    new_x, _, _, _ = target(bank, ix, ix)
    after = g(new_x)
    torch.testing.assert_close(after, prediction, rtol=0., atol=0.)
    torch.testing.assert_close(logits, d(new_x, combined(after)), rtol=0., atol=0.)


def test_real_and_generated_paths_share_condition_and_bounded_noise(case):
    _, x, obj, _, g, d = case
    out = g(x)
    noise = path_noise(obj, max_mm=.4, generator=torch.Generator().manual_seed(100))
    assert 0. < 50. * noise.norm(dim=-1).max() <= .4
    assert not path_noise(obj, max_mm=0.).any()
    with pytest.raises(ValueError):
        path_noise(obj, max_mm=1.01)
    calls = []
    hook = d.register_forward_pre_hook(lambda _, args: calls.append(args))
    loss = discriminator_loss(d, x, obj, out, noise=noise)
    hook.remove()
    assert len(calls) == 2
    for condition, _ in calls:
        torch.testing.assert_close(condition, x, rtol=0., atol=0.)
    real, fake = calls[0][1], calls[1][1]
    torch.testing.assert_close(real, obj + noise)
    torch.testing.assert_close(fake, combined(out) + noise)
    expected = .5 * (F.softplus(-d(x, real)).mean() + F.softplus(d(x, fake)).mean())
    torch.testing.assert_close(loss, expected)
    with pytest.raises(ValueError):
        discriminator_loss(d, x, obj, out, noise=noise[:, 0])
    large = torch.ones_like(noise)
    bounded = large / (50. * large.norm(dim=-1, keepdim=True))
    torch.testing.assert_close(discriminator_loss(d, x, obj, out, noise=large),
                               discriminator_loss(d, x, obj, out, noise=bounded))


def test_alternating_updates_and_matched_supervision(case):
    _, x, obj, touch, g, d = case
    control = copy.deepcopy(g)
    g_opt = torch.optim.SGD(g.parameters(), lr=.1)
    c_opt = torch.optim.SGD(control.parameters(), lr=.1)
    d_opt = torch.optim.SGD(d.parameters(), lr=.1)
    obj.requires_grad_()
    touch.requires_grad_()
    out = g(x)
    before = d.motion.weight.detach().clone()
    d_loss = discriminator_loss(d, x, obj, out)
    d_loss.backward()
    assert all(p.grad is None for p in g.parameters())
    assert obj.grad is None
    d_opt.step()
    d_opt.zero_grad(set_to_none=True)
    assert not torch.equal(before, d.motion.weight)
    frozen = copy.deepcopy(d.state_dict())
    total, supervised, adv = generator_loss(out, x, obj, touch, d, adversarial_weight=.1)
    expected = F.softplus(-d(x, combined(out))).mean()
    torch.testing.assert_close(adv, expected)
    torch.testing.assert_close(total, supervised + .1 * adv)
    center_grad, effect_grad = torch.autograd.grad(adv, out[:2], retain_graph=True)
    for v in (center_grad, effect_grad):
        assert torch.isfinite(v).all() and v.abs().sum() > 0
    # The zero-weight arm must exactly recover the existing supervised update.
    other = control(x)
    baseline, common, off = generator_loss(other, x, obj, touch, d)
    assert off.item() == 0.
    torch.testing.assert_close(baseline, motion_loss(other, obj, touch, x[4], 1.), rtol=0., atol=0.)
    torch.testing.assert_close(common, supervised, rtol=0., atol=0.)
    total.backward()
    baseline.backward()
    assert all(p.grad is None for p in d.parameters())
    assert obj.grad is None and touch.grad is None
    g_opt.step()
    c_opt.step()
    torch.testing.assert_close(frozen, d.state_dict(), rtol=0., atol=0.)
    assert all(p.requires_grad for p in d.parameters())
    assert not torch.equal(g.out[-1].weight, control.out[-1].weight)
    assert not torch.equal(combined(g(x)), combined(control(x)))


def test_supervised_control_needs_no_discriminator(case):
    _, x, obj, touch, g, _ = case
    out = g(x)
    loss, _, _ = generator_loss(out, x, obj, touch, contrast_weight=0.)
    torch.testing.assert_close(loss, motion_loss(out, obj, touch, x[4], 0.))
    with pytest.raises(ValueError):
        generator_loss(out, x, obj, touch, adversarial_weight=.1)
    with pytest.raises(ValueError):
        generator_loss(out, x, obj, touch, adversarial_weight=-.1)
