"""Compare a changed command with the original under two couplings.

The two forecasts have exactly the same distribution for each action.
The joint forecast changes. The shared calculation uses one contact rule
for both actions. Independent draws can explain the same starting state
with different rules. We can evaluate these assumptions on simulator forks.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.special import softmax

from continuation_learning import forest
from continuation_score import goal_average
from measured_training import observations
from motion_hypotheses import prepare
from motion_learner import weights
from response_memory import distances_to_goal
import spectrum_inquiry as iq

LIMIT = .10
TOLERANCE = 1.
MARGIN = 2.
TREES = 96
SIGMA = 6.
RULES = iq.EXPLANATIONS
COUPLINGS = ("shared", "independent")
DECISIONS = ("original", "best", "margin", "shared", "independent", "veto_shared", "veto_independent")
METRICS = ("distance", "benefit", "harm", "worsening", "change", "gain")


def mechanisms(x):
    """Apply the frozen training rules to consecutive blocks of actions."""
    n = x["request"].shape[1]
    if not n or x["finger"].shape != x["request"].shape[:-1]:
        raise ValueError("Supply a nonempty set of aligned commands")
    outputs = []
    for i in range(0, n, iq.COUNT):
        js = np.minimum(i+np.arange(iq.COUNT), n-1)
        block = {**x, **{k: x[k][:, js] for k in ("finger", "request")}}
        y = iq.mechanics(block, prepare(block))
        outputs.append(y[:, :min(n-i, iq.COUNT)])
    z = np.concatenate(outputs, axis=1)
    if z.shape != (len(x["hand"]), n, len(RULES), 3) or not np.isfinite(z).all():
        raise ValueError("Missing physical prediction")
    return z


def prior(n, anchor=True):
    if not anchor:
        return np.full((n, len(RULES)), 1./len(RULES))
    p = np.full((n, len(RULES)), .5/(len(RULES)-1))
    p[:, 0] = .5
    return p


def evidence(predicted, observed):
    """Compute one normalized set of rule weights per successful reading."""
    n = len(observed)
    if (observed.shape != (n, 3) or predicted.shape != (n, len(RULES), 3)
            or not np.isfinite(predicted).all() or not np.isfinite(observed).all()):
        raise ValueError("Expected one complete displacement reading per state")
    error = np.sum((predicted-observed[:, None])**2, axis=-1)
    return softmax(np.log(prior(n))-2.*np.log1p(error/SIGMA**2), axis=1)


def learn(train, camera, act, features, possible, query, seed, trees=TREES):
    rows, taken, labels = observations(train, camera, act)
    w = weights(train["task"], train["scene"], rows)
    responsibilities = evidence(possible[rows, taken], labels)
    model = forest(seed, trees).fit(features[rows], responsibilities, sample_weight=w)
    return model.predict(query), rows


@dataclass(frozen=True)
class Preferences:
    mean: np.ndarray
    shared: np.ndarray
    independent: np.ndarray

    def choices(self, limit=LIMIT, margin=MARGIN):
        p = self.mean
        if not (0. <= limit <= 1. and margin >= 0.):
            raise ValueError("Invalid risk limit or margin")
        best = p.argmin(2)
        improvement = p[:, :, 0]-p.min(2)
        actions = dict(original=np.zeros_like(best), best=best, margin=np.where(improvement > margin, best, 0))
        for key in COUPLINGS:
            allow = getattr(self, key) <= limit
            if not allow[:, :, 0].all():
                raise ValueError("The original action must be available")
            actions[key] = np.where(allow, p, np.inf).argmin(2)
            actions["veto_"+key] = np.where(take(allow, best), best, 0)
        return actions


@dataclass(frozen=True)
class Forecast:
    cost: np.ndarray
    paired: np.ndarray
    separate: np.ndarray

    @classmethod
    def build(cls, movement, goals, tolerance=TOLERANCE):
        if (movement.ndim != 4 or movement.shape[1] < 2 or movement.shape[-1] != 3 or
                goals.shape != (len(movement), 7, 3) or tolerance < 0. or
                not np.isfinite(movement).all() or not np.isfinite(goals).all()):
            raise ValueError("Use alternative commands, seven goals and finite predictions")
        cost = distances_to_goal(movement.swapaxes(1, 2), goals).transpose(0, 2, 3, 1)
        diff = cost[:, :, 1:, :, None]-cost[:, :, :1, None, :]
        separate = diff > tolerance
        return cls(cost, np.diagonal(separate, axis1=-2, axis2=-1), separate)

    def price(self, p):
        if (p.shape != (len(self.cost), self.cost.shape[-1]) or (p < 0.).any()
                or not np.allclose(p.sum(1), 1., rtol=0., atol=1.e-8)):
            raise ValueError("Supply probabilities that sum to one for each state")
        expected = np.einsum("ngak,nk->nga", self.cost, p)
        joint = np.zeros_like(expected)
        iid = np.zeros_like(expected)
        joint[:, :, 1:] = np.einsum("ngak,nk->nga", self.paired, p)
        iid[:, :, 1:] = np.einsum("ngakl,nkl->nga", self.separate, p[:, :, None]*p[:, None, :])
        # Choosing to continue always means executing exactly the same action.
        return Preferences(expected, np.clip(joint, 0., 1.), np.clip(iid, 0., 1.))


def take(prices, index):
    return np.take_along_axis(prices, index[:, :, None], axis=2)[:, :, 0]


def consequences(actual, action):
    paid = take(actual, action)
    gain = actual[:, :, 0]-paid
    values = (paid-actual.min(2), gain > TOLERANCE, gain < -TOLERANCE,
              np.maximum(-gain, 0.), action != 0, gain)
    return {k: goal_average(v) for k, v in zip(METRICS, values, strict=True)}


def evaluate(forecast, actual):
    """Reveal all simulated outcomes only after constructing both decisions."""
    if (actual.shape != forecast.mean.shape or actual.shape[1] != 7 or
            not np.isfinite(actual).all()):
        raise ValueError("Supply aligned simulated outcomes")
    actions = forecast.choices()
    proposal = forecast.mean[:, :, 1:].argmin(2)+1
    event = actual-actual[:, :, :1] > TOLERANCE
    occurred = take(event, proposal)
    fields = dict(base=goal_average(event[:, :, 1:].mean(2)), proposed=goal_average(occurred))
    for key in COUPLINGS:
        r = getattr(forecast, key)
        fields["brier_"+key] = goal_average(((r-event)**2)[:, :, 1:].mean(2))
        fields["selected_"+key] = goal_average((take(r, proposal)-occurred)**2)
        fields["risk_"+key] = goal_average(r[:, :, 1:].mean(2))
        fields["selected_risk_"+key] = goal_average(take(r, proposal))
    for key in DECISIONS:
        fields.update({key+"_"+k: v for k, v in consequences(actual, actions[key]).items()})
    return fields
