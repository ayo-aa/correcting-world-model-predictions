"""Learn a calibration from one or two previous interactions.

Development sees only the first 32 source tapes and known perturbations.
It fixes a second diagnostic and a pair of diagnostics, without inspecting
the new objectives. At evaluation the planner receives the candidate commands
and the measurements from the first trial. Each update then receives just the
reading of its chosen second experiment. The simulator also records what
would happen under the other possible choices for offline controls.
"""
from __future__ import annotations
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from calibration_belief import prior
from calibration_map import regime
from calibration_stream import response
from loop_plan import sha
from stream_design import (compress, metrics, policy, precommit, update, PRIMARY_STD, SAMPLES)
from stream_worlds import CONDITIONS, identity, SPANS, support, NOISE
from tempo_memory import TRAIN, fit

SCRIPTS = ("calibration_map.py", "calibration_belief.py", "calibration_stream.py",
           "calibration_probes.py", "tempo_memory.py", "stream_design.py",
           "stream_worlds.py", "stream_policy.py")
FIRST = ("raw", "offset", "end", "first18", "single")
AFTER = ("repeat", "ordinary", "fixed", "precommit", "uncertain", "information", "absolute",
         "active", "active_dense", "pooled_fixed", "pooled_active", "pair", "pooled_pair")
OPTIONS = tuple("second_"+str(k) for k in range(1, 11))
METHODS = FIRST+AFTER+OPTIONS
CONTRASTS = (("raw", "single"), ("offset", "single"), ("first18", "single"), ("end", "single"),
             ("single", "active"), ("repeat", "active"), ("ordinary", "active"),
             ("uniform", "active"), ("fixed", "active"), ("precommit", "active"),
             ("shuffled", "active"), ("uncertain", "active"), ("information", "active"),
             ("absolute", "active"), ("pooled_fixed", "fixed"), ("pooled_active", "active"),
             ("pooled_pair", "pair"), ("active", "pair"), ("active", "active_dense"))


@dataclass(frozen=True)
class Source:
    name: str
    seed: int
    start: np.ndarray
    commands: np.ndarray
    hand: np.ndarray
    noise: np.ndarray
    digest: str


def load_source(root, mode, seed):
    name, alt, _, _ = identity(seed, mode)
    folder = {"development": "stream-dev", "test": "stream-test", "check": "stream-check"}[mode]
    path = root/folder/f"history-{seed}.npz"
    if mode == "test" and {name, alt}.intersection(TRAIN):
        raise ValueError("Training overlap")
    x, hashes = support(root, (name, alt))
    with np.load(path, allow_pickle=False) as f:
        for k, val in (("code", sha(Path(__file__).with_name("stream_worlds.py"))), ("seed", seed),
                       ("source", name), ("ordinary", alt), ("families", CONDITIONS),
                       ("hashes", hashes), ("mode", mode)):
            np.testing.assert_array_equal(f[k], val)
        # Orientation libraries may round at machine precision on different hosts.
        np.testing.assert_allclose(f["moves"], x, rtol=0., atol=1.e-12)
        if np.any(f["support_flags"]):
            raise ValueError("Support failed simulator checks")
        sensor = np.random.default_rng([354191, seed]).normal(0., NOISE, (3, 36, 2))
        np.testing.assert_array_equal(f["noise"], sensor)
        return Source(name, seed, f["start"], f["moves"], f["hand"], sensor, sha(path))


@dataclass(frozen=True)
class Trace:
    baseline: np.ndarray
    gradient: np.ndarray
    design: np.ndarray
    basis: np.ndarray

    def measurements(self, source, trial, family):
        y = 1000.*source.hand[family, ..., :2].astype(float)-self.baseline+source.noise[trial]
        return np.einsum("cma,cm->ca", self.basis, y.reshape(len(self.design), -1))


def trace(model, start, commands):
    base, grad = map(np.stack, zip(*(response(model, start, u[:, :12]) for u in commands), strict=True))
    p = compress(grad)
    return Trace(base, grad, p.design, p.basis)


def learn_fixed(root, model, g, sigma):
    """Choose the best fixed tests on known development perturbations.

    The metric averages effects for hypothetical variants of past movements.
    The new objectives and their observed paths remain unavailable.
    """
    trials, files = [], {}
    for seed in SPANS["development"]:
        s = load_source(root, "development", seed)
        files[str(seed)] = s.digest
        t = trace(model, s.start, s.commands)
        for i in range(1, 5):
            b, _ = regime(seed, CONDITIONS[i])
            y1, y2 = (t.measurements(s, step, i) for step in (0, 1))
            loss = np.empty((11, 10))
            for a in range(11):
                state = update(prior(), t.design[a], y1[a], sigma)
                for j in range(1, 11):
                    est = update(state, t.design[j], y2[j], sigma).estimate()
                    loss[a, j-1] = (b-est)@g["effect"]@(b-est)
            trials.append(loss)
    surface = np.mean(trials, axis=0)
    a, j = np.unravel_index(surface[1:].argmin(), (10, 10))
    return dict(fixed=int(surface[0].argmin()+1), pair=[int(a+1), int(j+1)], fit=surface.tolist(),
                sources=files)


def setup(root, out):
    model = fit(root)
    g = metrics(root, model)
    file = out/"plan.json"
    out.mkdir(parents=True, exist_ok=True)
    if file.exists():
        raise FileExistsError(file)
    spec = dict(code={k: sha(Path(__file__).with_name(k)) for k in SCRIPTS}, train=TRAIN,
                model=model.tolist(), metric={k: v.tolist() for k, v in g.items()},
                names=METHODS, contrasts=CONTRASTS, seeds=SPANS["test"], families=CONDITIONS,
                sensor=NOISE, assumed=PRIMARY_STD, samples=SAMPLES,
                primary="RMS error in the predicted difference between two actual hand paths in XY, mm",
                cells="Three opposite pairs, 24 ticks, four familiar perturbations, all 64 test settings",
                comparison="Observe the first movement versus choose from both requested commands before observing it",
                extra="Mean XY error on each alternative, response under normal and unfamiliar settings",
                resample="Paired bootstrap by setting, with checks by source trajectory and target task",
                control="Evaluate the random policy in expectation and shuffle choices within identical first commands",
                estimator="Gaussian mixture over five pre-specified explanations of horizontal calibration",
                tuning="Select diagnostics from known development perturbations and 32 training commands")
    spec["design"] = learn_fixed(root, model, g, PRIMARY_STD)
    file.write_text(json.dumps(spec, indent=1, sort_keys=True, allow_nan=False)+"\n")
    print("Design", spec["design"]["fixed"], spec["design"]["pair"], sha(file))


def get_plan(out):
    p = out/"plan.json"
    spec = json.loads(p.read_text())
    assert spec["code"] == {k: sha(Path(__file__).with_name(k)) for k in SCRIPTS}
    assert list(METHODS) == spec["names"] and tuple(spec["seeds"]) == SPANS["test"]
    return spec, np.array(spec["model"]), {k: np.asarray(v) for k, v in spec["metric"].items()}


def choose(state, d, g, sigma, samples=SAMPLES):
    """All scores here depend exclusively on the first observation and proposed commands."""
    scores = policy(state, d[1:11], g, sigma, samples)
    return {k: int(v.argmin()+1) for k, v in scores.items()}, scores


def posterior(t, y1, y2, first, second, sigma, pooled=False):
    state = update(prior(pooled), t.design[first], y1[first], sigma)
    return update(state, t.design[second], y2[second], sigma)


def process(s, model, g, design, sigma=PRIMARY_STD, dense=True):
    t = trace(model, s.start, s.commands)
    d = t.design
    fixed = int(design["fixed"])
    pair = tuple(design["pair"])
    # The command-only controls choose before the observation loop.
    known = precommit(t.gradient, g, sigma)
    pre = int(known.argmin()+1)
    rows, choices, posterior_weights, expected = [], [], [], []
    for i in range(len(CONDITIONS)):
        y1, y2 = (t.measurements(s, j, i) for j in (0, 1))
        state = update(prior(), d[0], y1[0], sigma)
        adaptive, scores = choose(state, d, g, sigma)
        j = adaptive["active"]
        dense_choice = choose(state, d, g, sigma, 4*SAMPLES)[0]["active"] if dense else j
        steps = dict(repeat=0, ordinary=11, fixed=fixed, precommit=pre, **adaptive, active_dense=dense_choice)
        posterior_weights.append(state.probability)
        expected.append(np.stack([known, scores["active"], scores["absolute"]]))
        arm = 1000.*s.hand[i, 0, :, :2].astype(float)-t.baseline[0]+s.noise[0]
        early = compress(t.gradient[0, :18])
        from calibration_belief import update as final_position
        beta = dict(raw=np.zeros(6), offset=np.r_[arm[-1], np.zeros(4)],
                    end=final_position(prior(), t.gradient[0, -1], arm[-1], sigma).estimate(),
                    first18=update(prior(), early.design, early.transform(arm[:18]), sigma).estimate(),
                    single=state.estimate())
        ids = dict(raw=(-1, -1), **{k: (0, -1) for k in FIRST[1:]})
        # Estimate all counterfactuals only after every acquisition decision is complete.
        estimates = [update(state, d[k], y2[k], sigma).estimate() for k in range(12)]
        for k, ix in steps.items():
            ids[k], beta[k] = (0, ix), estimates[ix]
        for k, label in enumerate(OPTIONS, 1):
            ids[label], beta[label] = (0, k), estimates[k]
        for label, ii in (("pooled_fixed", (0, fixed)), ("pooled_active", (0, j)), ("pair", pair),
                          ("pooled_pair", pair)):
            ids[label] = ii
            beta[label] = posterior(t, y1, y2, *ii, sigma, pooled=label.startswith("pooled")).estimate()
        rows.append(np.stack([beta[k] for k in METHODS]))
        choices.append(np.stack([ids[k] for k in METHODS]))
    return np.stack(rows), np.stack(choices), np.stack(posterior_weights), np.stack(expected)


def main(root, plan, out, mode, sigma):
    spec, model, g = get_plan(plan)
    if mode == "test" and not (plan/"locked.json").is_file():
        raise ValueError("Freeze the evaluation code before opening test trials")
    if mode == "test":
        lock = json.loads((plan/"locked.json").read_text())
        assert lock["plan"] == sha(plan/"plan.json")
        assert lock["score"] == sha(Path(__file__).with_name("stream_score.py"))
    sources, records = [], []
    for seed in SPANS[mode]:
        s = load_source(root, mode, seed)
        sources.append(s)
        records.append(process(s, model, g, spec["design"], sigma))
        if len(records) % 8 == 0:
            print("Processed", len(records), s.name, flush=True)
    beta, probes, prob, risk = map(np.stack, zip(*records, strict=True))
    assert np.isfinite(beta).all() and np.isfinite(risk).all()
    out.mkdir(exist_ok=False)
    np.savez_compressed(out/"experience.npz", methods=METHODS, conditions=CONDITIONS, mode=mode,
        beta=beta, probes=probes, coefficients=model, weights=prob, expected=risk, sigma=sigma,
        seeds=SPANS[mode], names=[s.name for s in sources], hashes=[s.digest for s in sources],
        design=sha(plan/"plan.json"))
    print(mode, sigma, beta.shape)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("plan", type=Path)
    p.add_argument("--mode", choices=("plan", *SPANS), default="plan")
    p.add_argument("--out", type=Path)
    p.add_argument("--sigma", type=float, default=PRIMARY_STD)
    a = p.parse_args()
    if a.mode == "plan":
        setup(a.root, a.plan)
    else:
        main(a.root, a.plan, a.out, a.mode, a.sigma)
