"""Choose one continuation to teach a predictor about new movements.

Each training context is an independently supplied logged state. The selector
requests at most one outcome per context. Labels arrive after selection.
The prediction model is shared across all selection rules. The linearized
response model is used only to choose data. It receives no evaluation goals.
"""
from __future__ import annotations

import numpy as np
from scipy.special import expit, logit

from continuation_data import INPUTS, project
from continuation_learning import K
from response_score import outcomes

NOISE = 12.
PRIOR = .8
FIXED = ("native", "random", "balanced", "open", "closed", "alternate", "reverse")
ADAPTIVE = ("uncertain", "expected", "contrast", "camera", "camera_expected")
STRATEGIES = FIXED+ADAPTIVE


def episodes(tasks, scenes, seed):
    """Shuffle episodes within tasks, interleave tasks, keep calls in order."""
    names = sorted(set(tasks))
    if len(names) != 2:
        raise ValueError("Two source tasks required")
    rng = np.random.default_rng(seed+12127)
    ids = [rng.permutation(np.unique(scenes[tasks == t])) for t in names]
    if len(ids[0]) != len(ids[1]):
        raise ValueError("Different counts per task")
    base = []
    for j in range(len(ids[0])):
        for k in rng.permutation(2):
            ix = np.flatnonzero((tasks == names[k]) & (scenes == ids[k][j]))
            base.append(ix)
    order = np.concatenate(base)
    if not np.array_equal(np.sort(order), np.arange(len(tasks))):
        raise ValueError("Missing episodes")
    return order, np.cumsum([len(t) for t in base])


def fixed(p, order, seed):
    """Return nonadaptive exposure schedules in the original row order."""
    n = len(order)
    rng = np.random.default_rng(seed)
    actions = rng.integers(1, K, size=n)
    direction = (actions-1) % 6
    alternate = np.empty(n, int)
    alternate[order] = np.arange(n) % 2
    balanced = np.empty(n, int)
    balanced[order] = np.concatenate([rng.permutation(np.arange(1, K))
                                      for _ in range((n+K-2)//(K-1))])[:n]
    reverse = p["finger"][:, 0].mean(1) < .5
    return dict(native=np.zeros(n, int), random=actions, balanced=balanced,
                open=13+direction, closed=19+direction, alternate=13+direction+6*alternate,
                reverse=13+direction+6*reverse)


def basis(p, error=True):
    """Construct geometry, finger schedule and recent image measurements.

    The model predicts a fraction of commanded motion. The initial fraction
    is higher for closed fingers. The learnable weights are shared across
    objects, tasks and axes. A reading can teach the model how the physical
    response depends on the other candidate movements.
    """
    if set(p) != set(INPUTS):
        raise ValueError("Pass only permitted information")
    grip, tip = p["finger"], p["pinch"]
    uv = project(tip[:, [3, 9]])
    start, end = p["past"][:, 1, 0], p["now"][:, 0]
    seen = start[:, 0]*end[:, 0]
    motion = end[:, 1:3]-start[:, 1:3]
    delta = uv[:, 1]-uv[:, 0]
    camera = (motion*delta).sum(1)/((delta**2).sum(1)+4.)
    gap = np.linalg.norm(end[:, 1:3]-uv[:, 1], axis=-1)
    h = p["hand"][:, -1, 7]
    state = np.column_stack([np.ones(len(h)), h, (h > .10) & (h < .63),
                             np.tanh((tip[:, -1, 2]-.06)/.04), end[:, 0]*np.exp(-gap/10.),
                             seen*np.clip(camera, -1., 1.), seen])
    z = p["dream"][:, :2, 0]
    predicted = z[:, 1, 1:3]-z[:, 0, 1:3]
    mismatch = (motion-predicted)*seen[:, None]*z[:, 0, :1]*z[:, 1, :1]
    if error:
        state = np.column_stack([state, np.tanh(mismatch/5.)])
    arm = p["request"][:, :, -1]
    norm = np.linalg.norm(arm, axis=-1)
    g = grip.mean(-1)
    signal = np.stack([np.ones_like(g), g, grip[:, :, 0], grip[:, :, -1],
                       np.tanh((g-h[:, None])*3.), np.tanh(arm[:, :, 2]/40.),
                       np.tanh(norm/50.)], axis=-1)
    phi = (signal[..., None]*state[:, None, None, :]).reshape(len(arm), K, -1)/2.
    offset = logit(.1+.8*g)
    return phi, offset, arm


def response(phi, offset, arm, mean, covariance):
    """Current motion estimates and posterior covariance in coupling space."""
    p = expit(np.einsum("ij,j->i", phi, mean)+offset)
    gradient = (p*(1.-p))[:, None]*phi
    k = np.einsum("ij,jk->ik", gradient, covariance)
    v = np.einsum("ij,kj->ik", k, gradient)
    return p[:, None]*arm, k, v


def values(arm, v):
    """Expected reduction in squared differences, using one scalar observation.

    The scalar is object displacement along the selected command direction.
    At each candidate, v gives the covariance of the unknown fraction. The
    reduction in a difference is the squared norm of its covariance with the
    observation, divided by the observation variance.
    """
    length = np.linalg.norm(arm, axis=-1)
    variance = np.maximum(np.diag(v)*length**2, 0.)
    cross = v[:, 1:, None]*arm[None, 1:]*length[:, None, None]
    x, g = outcomes(cross)
    effect = .5*((x*x).sum(-1).mean((1, 2))+(g*g).sum(-1).mean(1))
    return effect/(variance+NOISE**2), variance


def update(mean, covariance, motion, predicted, k, variance, measured):
    length = np.linalg.norm(motion)
    if length < 1.e-8:
        return mean, covariance
    direction = motion/length
    error = np.sum((measured-predicted)*direction)
    if not np.isfinite(error):
        raise ValueError("Nonfinite measurement")
    cov = length*k
    step = cov/(variance+NOISE**2)
    # Limit the influence of a single abnormal simulated ejection.
    mean = mean+step*np.clip(error, -4.*NOISE, 4.*NOISE)
    covariance = covariance-np.outer(step, cov)
    return mean, .5*(covariance+covariance.T)


def choose(b, order, strategy, read):
    """Use real outcomes only in the adaptive rules, one per earlier state."""
    phi, bias, arm = b
    if strategy not in ("contrast", "expected", "uncertain"):
        raise ValueError("Unknown strategy")
    n, a, d = phi.shape
    assert len(order) == n and a == K
    mean, covariance = np.zeros(d), np.eye(d)*PRIOR**2
    selected = np.full(n, -1)
    for i in order:
        pred, k, v = response(phi[i], bias[i], arm[i], mean, covariance)
        wc, var = values(arm[i], v)
        target = var if strategy == "uncertain" else wc
        j = 1+int(target[1:].argmax())
        selected[i] = j
        real = pred[j] if strategy == "expected" else read(int(i), j)
        mean, covariance = update(mean, covariance, arm[i, j], pred[j], k[j], var[j], real)
    assert np.all(selected >= 1) and np.linalg.eigvalsh(covariance).min() > -1.e-8
    return selected


def select(p, tasks, scenes, seed, read):
    """Cross previous outcomes with access to the Praxis video discrepancy.

    The camera and camera_expected selectors use the observed history only.
    The contrast and expected selectors also use the discrepancy in the
    imagined motion. The expected versions always assume zero innovation.
    """
    order, cut = episodes(tasks, scenes, seed)
    schedules = fixed(p, order, seed)
    full, prior = basis(p), basis(p, error=False)
    for mode in ADAPTIVE:
        b = prior if mode in ("camera", "camera_expected") else full
        rule = {"camera": "contrast", "camera_expected": "expected"}.get(mode, mode)
        schedules[mode] = choose(b, order, rule, read)
    return schedules, order, cut
