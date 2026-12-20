"""Check proposal boundaries, coordinate invariance and the two surface scores."""
import pytest
import torch

from contact_model import SurfaceMotion, target
from grip_value import GripValue, rule_score
from response_design import HISTORY, HORIZON as H, MAX_OBJECTS as K


@pytest.fixture(autouse=True)
def fixed_initialization():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1729)
        yield


def batch():
    g = torch.Generator().manual_seed(152)
    n = 6
    hand = torch.zeros(n, HISTORY + 1, 11)
    hand[..., 3] = .1
    obj = torch.randn((1, HISTORY + 1, K, 3), generator=g).expand(n, -1, -1, -1).clone() * .03
    mask = torch.tensor([[1., 1., 1., 0., 0.]]).expand(n, -1).clone()
    command = torch.zeros(n, H, 13)
    command[..., 2] = torch.linspace(0., .04, H)
    command[..., 12] = torch.linspace(0., 1., H) * torch.linspace(.2, .95, n)[:, None]
    x = (torch.zeros(n, HISTORY, 13), hand, obj, torch.full((n, K, 3), .025), mask, command)
    goal = torch.zeros(n, K, 8)
    goal[:, :2] = torch.tensor([1., .09, .04, 0., .01, .01, 1., 1.])
    center = torch.randn((n, H, K, 3), generator=g) * .2
    delta = torch.randn((n, H, K, 3), generator=g) * .1
    logits = torch.randn((n, 2, H, K), generator=g)
    realism = torch.randn((n, 2), generator=g)
    return x, (center, delta, logits), goal, realism


def test_surface_swap_and_action_permutation():
    x, out, goal, realism = batch()
    model = GripValue()
    scores = model(x, out, goal, realism)
    rule = rule_score(x, out, goal)
    assert scores.shape == rule.shape == (6, 2)
    center, delta, logits = out
    swap = center, -delta, logits.flip(1)
    torch.testing.assert_close(model(x, swap, goal, realism.flip(1)), scores.flip(1))
    torch.testing.assert_close(rule_score(x, swap, goal), rule.flip(1))
    order = torch.tensor([4, 1, 2, 0, 5, 3])
    y = tuple(v[order] for v in x)
    forecast = tuple(v[order] for v in out)
    torch.testing.assert_close(model(y, forecast, goal[order], realism[order]), scores[order])
    torch.testing.assert_close(rule_score(y, forecast, goal[order]), rule[order])
    torch.testing.assert_close(model(tuple(v[:1] for v in x), tuple(v[:1] for v in out),
                                     goal[:1], realism[:1]), scores[:1])


def test_condition_specific_forecasts_stay_separate():
    x, (center, delta, logits), goal, realism = batch()
    model = GripValue()
    base = center, delta, logits
    step = torch.zeros_like(delta)
    step[..., 2] = .8
    # Increasing the center by half the added contrast keeps the low path fixed.
    revised = center + .5 * step, delta + step, logits
    before = model(x, base, goal, realism)
    after = model(x, revised, goal, realism)
    torch.testing.assert_close(before[:, 0], after[:, 0])
    assert not torch.allclose(before[:, 1], after[:, 1])
    torch.testing.assert_close(rule_score(x, base, goal)[:, 0], rule_score(x, revised, goal)[:, 0])


def test_object_permutation_and_corrupt_padding():
    x, out, goal, realism = batch()
    model = GripValue()
    expected = model(x, out, goal, realism)
    rule = rule_score(x, out, goal)
    p = torch.tensor([4, 2, 3, 0, 1])
    x[2][:, :, 3:] = torch.nan
    x[3][:, 3:] = torch.nan
    goal[:, 3:] = torch.nan
    out[0][:, :, 3:] = torch.nan
    out[1][:, :, 3:] = torch.nan
    out[2][..., 3:] = torch.nan
    y = x[0], x[1], x[2][:, :, p], x[3][:, p], x[4][:, p], x[5]
    forecast = out[0][:, :, p], out[1][:, :, p], out[2][..., p]
    result = model(y, forecast, goal[:, p], realism)
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(rule_score(y, forecast, goal[:, p]), rule)
    result.sum().backward()
    assert all(torch.isfinite(w.grad).all() for w in model.parameters())
    x[4].zero_()
    assert torch.isfinite(model(x, out, goal)).all()
    torch.testing.assert_close(rule_score(x, out, goal), torch.zeros_like(rule))


def test_common_translation_and_yaw_preserve_scores():
    x, out, goal, realism = batch()
    model = GripValue()
    expected = model(x, out, goal, realism)
    rule = rule_score(x, out, goal)
    rotate = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    shift = torch.tensor([.5, -.2, .1])
    for v in (x[1][..., :3], x[1][..., 4:7], x[2], x[5][..., :3]):
        v.copy_(v @ rotate + shift)
    goal[..., 1:4] = goal[..., 1:4] @ rotate
    forecast = out[0] @ rotate, out[1] @ rotate, out[2]
    torch.testing.assert_close(model(x, forecast, goal, realism), expected)
    torch.testing.assert_close(rule_score(x, forecast, goal), rule)


def test_matched_controls_and_proposal_timing():
    x, out, goal, realism = batch()
    model = GripValue()
    trigger = GripValue(trigger_only=True)
    trigger.load_state_dict(model.state_dict())
    assert sum(w.numel() for w in model.parameters()) == 2217
    direct = model(x, None, goal)
    assert direct[:, 0].unique().numel() == 6
    torch.testing.assert_close(direct, direct.flip(1))
    torch.testing.assert_close(direct, model(x, None, goal, realism))
    control = trigger(x, out, goal, realism)
    torch.testing.assert_close(control, trigger(x, None, torch.zeros_like(goal)))
    # Reversing the command preserves the trigger and changes closure timing.
    x[-1][..., 12] = x[-1][..., 12].flip(1)
    torch.testing.assert_close(control, trigger(x, out, goal, realism))
    assert not torch.allclose(direct, model(x, None, goal))
    assert not torch.allclose(model(x, out, goal), model(x, out, goal, realism))
    with pytest.raises(ValueError):
        model(x, out, goal, realism[:, 0])


def test_motion_contract_hides_outcomes_and_cache_supports_learning():
    x, _, goal, realism = batch()
    columns = ("past", "prior_hand", "prior_obj", "size", "mask")
    data = {k: v[:1] for k, v in zip(columns, x[:-1], strict=True)}
    data.update(requested=x[-1][None], hand=torch.zeros(1, 3, 6, H, 11),
                obj=torch.zeros(1, 3, 6, H, K, 3), touch=torch.zeros(1, 3, 6, H, K))
    model = GripValue()
    predictor = SurfaceMotion(width=8)
    i = torch.zeros(6, dtype=torch.long)
    a = torch.arange(6)
    with torch.no_grad():
        before = target(data, i, a)[0]
        expected = model(before, predictor(before), goal, realism)
        for key in ("hand", "obj", "touch"):
            data[key].fill_(torch.nan)
        after = target(data, i, a)[0]
        features = model.features(after, predictor(after), goal, realism)
    actual = model.score(*features)
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    assert all(w.grad is None for w in predictor.parameters())
    assert all(torch.isfinite(w.grad).all() for w in model.parameters())


def test_rule_progress_for_lift_approach_and_exit_with_tolerances():
    x, (center, delta, logits), goal, _ = batch()
    logits.fill_(-1000.)
    goal.zero_()
    goal[:, 0, 0] = 1.
    goal[:2, 0, 3] = .05
    goal[2:4, 0, 1] = .10
    goal[2:4, 0, 6] = 1.
    goal[4:, 0, 6] = -1.
    goal[:, 0, 4] = .025
    center.zero_()
    center[0, :, 0, 2] = 1.5
    center[1, :, 0, 2] = -.5
    center[2:, :, 0, 0] = torch.tensor([2., -.5, .8, .2])[:, None]
    expected = torch.tensor([1., -.5, 1.5, -.5, .5, .2])
    score = rule_score(x, (center, delta.zero_(), logits), goal)
    torch.testing.assert_close(score, expected[:, None].expand(-1, 2))


def test_rule_rewards_grasp_then_release_at_goal():
    x, (center, delta, logits), goal, _ = batch()
    x[2].zero_()
    x[-1][..., :3].zero_()
    x[-1][..., 12] = 1.
    center.zero_()
    delta.zero_()
    logits[:, 0].fill_(-1000.)
    logits[:, 1].fill_(1000.)
    # An aligned grasp earns half a distance unit while the goal is distant.
    torch.testing.assert_close(rule_score(x, (center, delta, logits), goal),
                               torch.tensor([[0., .5]]).expand(6, -1))
    goal[..., 1:4].zero_()
    torch.testing.assert_close(rule_score(x, (center, delta, logits), goal),
                               torch.tensor([[.5, 0.]]).expand(6, -1))
