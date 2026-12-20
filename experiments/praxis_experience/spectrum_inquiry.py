"""Plan a single training movement that can teach the robot about other actions.

Every planner sees the same states and a common set of prescribed movements.
Free choices use either a fixed rule, the variance of a proposed result, or
the expected reduction in error for differences between movements. Earlier
sensor readings adjust the weights of the physical explanations. Only the
selector can see the video in the main comparison. Goals remain unavailable.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import softmax

from continuation_inquiry import episodes
from motion_baseline import evidence
from motion_hypotheses import prepare, OPTIONS
from spectrum_capture import MODES

COUNT = len(MODES)
SIGMA = 6.
KERNEL = 1.5
FORCED = (2, 3, 6, 7)
BASIC = ("native", "random", "balanced", "full", "small", "reverse", "mix")
ADAPT = ("prior", "uncertain", "sense", "video")
CONTROLS = ("shuffle",)
STRATEGIES = BASIC+ADAPT+CONTROLS
CONTRASTS = ((3, 2), (5, 4), (7, 6), (9, 8))
CUTS = (.25, .4, .6, .75)
EXPLANATIONS = OPTIONS+tuple(f"command-{v}" for v in CUTS)+tuple(f"release-{v}" for v in CUTS)


def mechanics(x, menu):
    """Return a set of possible displacement functions, in millimeters.

    Four closure thresholds gate hand movement. Another four let an object
    move down when it leaves the hand. No simulator state enters the rules.
    """
    u, g = x["request"], x["finger"]
    z = evidence(x)
    if u.shape[1] != COUNT:
        raise ValueError("Use the ten training movements")
    du = np.diff(u, axis=2, prepend=np.zeros_like(u[:, :, :1]))
    gate, drop = [], []
    for t in CUTS:
        closed = g >= t
        direct = (du*closed[..., None]).sum(2)
        gate.append(direct)
        # A simple latched grasp can keep an object attached during motion.
        active = (z["valid"] & (np.linalg.norm(z["relative"], axis=1) <= 35.)
                  & (x["hand"][:, 7] > .1) & (x["hand"][:, 7] < .9))
        held = np.broadcast_to(active[:, None], closed.shape[:2]).copy()
        y = np.zeros_like(direct)
        delay = np.zeros_like(held, int)
        p = np.zeros_like(y)
        for i in range(12):
            dist = np.linalg.norm(p-(z["relative"][:, None]+y), axis=-1)
            detached = held & ~closed[..., i]
            pickup = (dist <= 35.) & (g[..., i] >= max(t, .5))
            delay = np.where(detached, 1, np.where(delay > 0, delay+1, 0))
            held = (held & ~detached) | pickup
            delay = np.where(held, 0, delay)
            y += held[..., None]*du[..., i, :]
            p = u[:, :, i]
        height = z["xyz"][:, None, 2]+y[..., 2]
        y[..., 2] -= np.minimum(.5*9810.*(delay/15.)**2, np.maximum(0., height-25.))
        drop.append(np.where(z["valid"][:, None, None], y, direct))
    return np.concatenate([menu.endpoints, np.stack(gate+drop, axis=2)], axis=2)


def context(x, use_video):
    """Compare situations using only hand and camera readings and the proposal."""
    z = evidence(x)
    g = x["finger"][:, 0]
    u = x["request"][:, 0]
    gap = z["relative"]
    h = x["hand"][:, 7]
    state = np.column_stack([z["valid"], np.tanh(gap/35.), np.tanh(z["xyz"][:, 2]/80.),
                             np.tanh(u[:, -1]/60.), 2.*h, g[:, 0], g[:, -1], g.mean(-1),
                             np.linalg.norm(gap, axis=1) <= 35.])
    if not use_video:
        return state
    now, first, later = x["now"], x["forecast"][:, 0], x["forecast"][:, 1]
    def offset(a, b):
        both = (a[..., 0] > 0.) & (b[..., 0] > 0.)
        d = np.tanh((b[..., 1:3]-a[..., 1:3])/12.)*both[..., None]
        return np.column_stack([both, d.reshape(len(d), -1)])
    return np.column_stack([state, offset(now, first), offset(first, later)])


def values(outcomes, prob, sigma=SIGMA):
    """Estimate the value of observing each displacement before seeing it.

    For a vector observation Y and a target contrast D, the best linear
    estimator reduces mean squared error by trace(C_DY V_Y^-1 C_YD).
    V_Y includes isotropic sensor noise. Average the reduction across the
    four contrast vectors. All entries keep the arm path fixed within a pair.
    """
    if (outcomes.shape != (COUNT, len(prob), 3) or sigma <= 0. or not np.isfinite(outcomes).all()
            or np.any(prob < 0.) or abs(prob.sum()-1.) > 1.e-8):
        raise ValueError("Expected a distribution over finite physical outcomes")
    residual = outcomes-np.einsum("akj,k->aj", outcomes, prob)[:, None]
    d = np.concatenate([residual[u]-residual[v] for u, v in CONTRASTS], axis=1)
    weighted = residual*prob[None, :, None]
    cov = np.einsum("aki,akj->aij", weighted, residual)
    cross = np.einsum("aki,kj->aij", weighted, d)
    inverse = np.linalg.solve(cov+sigma**2*np.eye(3), cross)
    gain = np.einsum("aij,aij->a", cross, inverse)/len(CONTRASTS)
    return gain, np.trace(cov, axis1=1, axis2=2)


@dataclass(frozen=True)
class Library:
    physical: np.ndarray
    kernels: dict

    @classmethod
    def create(cls, x):
        m = mechanics(x, prepare(x))
        similarities = {}
        for v in ("sense", "video"):
            f = context(x, v == "video")
            similarities[v] = np.exp(-.5*cdist(f, f, "sqeuclidean")/KERNEL**2)
        return cls(m, similarities)

    def prior(self, ix, history, loss, mode):
        k = self.physical.shape[2]
        if not len(history) or mode == "prior":
            return np.repeat(1./k, k)
        weights = self.kernels["video" if mode == "video" else "sense"][ix, history]
        # The earlier readings with the most similar geometry carry the most weight.
        if len(weights) > 16:
            keep = np.argpartition(-weights, 15)[:16]
            weights = weights[keep]
            history = history[keep]
        score = -2.*np.einsum("i,ij->j", weights, loss[history])/(1.+weights.sum())
        return softmax(score)


def schedule(x, order, seed):
    """Reserve a matched set of four out of eight positions at random."""
    n = len(order)
    if not np.array_equal(np.sort(order), np.arange(n)):
        raise ValueError("Require one decision per training state")
    rng = np.random.default_rng(seed+743)
    mandatory = np.full(n, -1, int)
    for j in range(0, n, 8):
        valid = rng.permutation(order[j:j+8])
        keep = valid[:len(valid)//2]
        mandatory[keep] = rng.permutation(FORCED)[:len(keep)]
    def cycle(options):
        z = np.zeros(n, int)
        z[order] = np.concatenate([rng.permutation(options) for j in range(0, n, len(options))])[:n]
        return z
    full = cycle([6, 7])
    small = cycle([2, 3])
    free = rng.integers(1, COUNT, n)
    result = dict(native=np.zeros(n, int), random=free, balanced=cycle(np.arange(1, COUNT)),
                  full=full, small=small, reverse=np.where(x["finger"][:, 0].mean(-1) < .5, 7, 6),
                  mix=np.where(mandatory == -1, free, mandatory))
    return result, mandatory


def simulate(lib, order, mandatory, read, seed, mode):
    if mode not in ADAPT:
        raise ValueError("Unknown experiment selector")
    n = len(order)
    if not np.array_equal(np.sort(order), np.arange(n)) or len(lib.physical) != n:
        raise ValueError("Invalid sequence of starting states")
    if mandatory.shape != (n,) or not np.all(np.isin(mandatory, (-1,)+FORCED)):
        raise ValueError("Invalid matched selections")
    tie = np.random.default_rng(seed+847).random((n, COUNT-1))
    chosen = np.full(n, -1, int)
    logloss = np.zeros((n, len(EXPLANATIONS)))
    usable = np.empty(n, int)
    count = 0
    for i in order:
        hypotheses = lib.physical[i]
        a = mandatory[i]
        if a < 0:
            p = lib.prior(i, usable[:count], logloss, mode)
            gain, spread = values(hypotheses, p)
            score = spread[1:] if mode == "uncertain" else gain[1:]
            ties = np.flatnonzero(np.isclose(score, score.max(), atol=1.e-10, rtol=1.e-9))
            a = int(ties[np.argmax(tie[i, ties])])+1
        chosen[i] = a
        # The reader supplies no outcome until the action has been selected.
        reading = read(int(i), int(a))
        if reading is None:
            continue
        if reading.shape != (3,) or not np.isfinite(reading).all():
            raise ValueError("Invalid camera feedback")
        dist2 = ((hypotheses[a]-reading)**2).sum(-1)
        logloss[i] = np.log1p(dist2/SIGMA**2)
        usable[count] = i
        count += 1
    if not np.all(chosen > 0):
        raise ValueError("Missing action")
    return chosen


def experiment(lib, x, tasks, scenes, camera, seed):
    """Return assignment indices. Each planner can inspect one outcome per state."""
    order, _ = episodes(tasks, scenes, seed)
    assignments, required = schedule(x, order, seed)
    for key in ADAPT:
        seen = np.full(len(order), -1, int)
        def read(i, a):
            if seen[i] >= 0:
                raise ValueError("An observation was requested twice")
            seen[i] = a
            return camera["motion"][i, a].copy() if camera["ok"][i, a] else None
        selected = simulate(lib, order, required, read, seed, key)
        np.testing.assert_array_equal(selected, seen)
        assignments[key] = selected
    # Offline diagnostic. Keep the realized frequency of the video selector's
    # free actions in each task while removing their association with states.
    rng = np.random.default_rng(seed+3500)
    shuffled = assignments["video"].copy()
    for task in sorted(set(tasks)):
        j = np.flatnonzero((tasks == task) & (required == -1))
        shuffled[j] = shuffled[rng.permutation(j)]
    assignments["shuffle"] = shuffled
    ix = required > 0
    for key in ("mix",)+ADAPT+CONTROLS:
        np.testing.assert_array_equal(assignments[key][ix], required[ix])
    return assignments, required, order
