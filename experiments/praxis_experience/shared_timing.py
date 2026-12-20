"""Check whether sharing one timing score across possible command ages helps.

Use the same 39 distances, training query distribution and output family as
learned_response. Comparisons on the original draw are exploratory. The
second draw is a pre-specified check of sampling sensitivity on reused scenes.
"""
from pathlib import Path
import argparse
import json

import numpy as np
import torch
from torch import nn

from learned_response import (BASE, FIT, H, READ, SEEDS, TASKS, WORLDS, MotionCorrection,
                              read, signature)
from learned_response_score import contrast, measures, summarize

FIELDS = ("hand_endpoint_error", "opposite_action_effect_error", "goal_distance", "choice_regret")


class SharedTiming(nn.Module):
    """Apply the same small MLP to each of the 13 possible command ages."""
    def __init__(self):
        super().__init__()
        self.scorer = nn.Sequential(nn.Linear(3, 16), nn.GELU(), nn.Linear(16, 1, bias=False))
        nn.init.zeros_(self.scorer[-1].weight)

    def logits(self, observations):
        z = observations.unflatten(-1, (3, H + 1)).transpose(-2, -1)
        return self.scorer(z).squeeze(-1)

    def forward(self, query, observations):
        weights = self.logits(observations).softmax(-1)
        # signature() enumerates ages 0..H, with 0 the latest command.
        # The H-th value is the initial displacement, which is zero.
        return (weights[..., :H, None] * query.flip(-2)).sum(-2)


class LinearTiming(SharedTiming):
    """Train just three coefficients with identical age sharing and observations."""
    def __init__(self):
        nn.Module.__init__(self)
        self.scorer = nn.Linear(3, 1, bias=False)
        nn.init.zeros_(self.scorer.weight)


def fit(data, seed, steps=1200, linear=False):
    torch.manual_seed(seed)
    x, y, scene, _ = data
    # Create both models in this order to preserve the original draw sequence.
    full = SharedTiming()
    with torch.random.fork_rng(devices=[]):
        simple = LinearTiming()
    model = simple if linear else full
    # A scalar linear layer needs to learn a conversion from normalized
    # distances to logits. Its step size sets the logit units directly.
    opt = torch.optim.Adam(model.parameters(), lr=.15 if linear else .004)
    for _ in range(steps):
        q, s = torch.randint(len(x), (2, 192))
        keep = scene[q] != scene[s]
        q, s = q[keep], s[keep]
        if not len(q):
            raise ValueError("Training needs multiple scenes")
        w = torch.randint(len(FIT), (len(q),))
        a = torch.randint(3, 11, (len(q),))
        probe = torch.randint(3, (len(q),))
        z = signature(x[s, probe], y[s, w, probe])
        pred = model(x[q, a], z)
        loss = ((pred-y[q, w, a, -1]).square().sum(-1)+.09).sqrt().mean()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite objective")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model.eval()


def train(root, folder, linear=False):
    folder.mkdir(parents=True, exist_ok=True)
    for name in TASKS:
        data = read(root, name, "train")
        for seed in SEEDS:
            path = folder / (("linear-" if linear else "") + f"{name}-{seed}.pt")
            if path.exists():
                raise FileExistsError(path)
            m = fit(data, seed, linear=linear)
            torch.save(m.state_dict(), path)
            print("Fitted", name, seed, flush=True)


def lag_match(query, probe, observations, max_shift):
    # Compare offsets using raw distances rather than the normalized signature.
    shifts = torch.arange(max_shift + 1)
    indices = (torch.tensor(READ)[None]-1-shifts[:, None]).clamp(min=0)
    errors = (probe[:, indices]-observations[:, None]).square().sum((-1, -2))
    lag = errors.argmin(-1)
    return query[torch.arange(len(query)), :, H-1-lag, :]


def estimates(original, shared, linear, query, probe, observed, unrelated):
    actual = signature(probe, observed)[:, None]
    wrong = signature(probe, unrelated)[:, None]
    match = actual.reshape(len(actual), 3, H+1).square().sum(1).argmin(1)
    history = torch.cat((query.flip(-2), torch.zeros_like(query[:, :, :1])), dim=-2)
    return {"prior": original(query), "original": original(query, actual),
            "memory": shared(query, actual), "wrong": shared(query, wrong),
            "linear": linear(query, actual),
            "delay": lag_match(query, probe, observed, 4),
            "full_match": lag_match(query, probe, observed, H-1),
            "normalized_match": history[torch.arange(len(query)), :, match],
            "command": query[:, :, -1]}


def direction(support, evaluation, folder, new, src, dst):
    p, obs, pi, pc = read(support, src, "eval")
    u, y, qi, _ = read(evaluation, dst, "eval")
    first = torch.where(pc == 0)[0]
    assert torch.equal(pi[first], torch.arange(2200, 2208))
    assert torch.equal(qi.unique(), torch.arange(2200, 2208))
    group = (qi-2200) ^ (4 if dst == TASKS[1] else 0)
    index = first[(qi-2200) ^ 4]
    assert bool((pi[index] != qi).all())
    models = []
    for seed in SEEDS:
        pair = MotionCorrection(), SharedTiming()
        for m, d in zip(pair, (folder, new), strict=True):
            m.load_state_dict(torch.load(d / f"{src}-{seed}.pt", map_location="cpu", weights_only=True))
            m.eval()
        linear = LinearTiming()
        linear.load_state_dict(torch.load(new / f"linear-{src}-{seed}.pt", weights_only=True, map_location="cpu"))
        models.append((*pair, linear.eval()))
    results = {}
    for subset, worlds in (("unseen", range(len(FIT), len(WORLDS))),
                           ("normal", [BASE]), ("fit", range(len(FIT)))):
        out = []
        for w in worlds:
            friction, lag = WORLDS[w]
            # The middle training delay has no mirror. Use a different lag here too.
            wrong = WORLDS.index((friction, 4-lag if lag != 2 else 0))
            assert w != wrong
            for a, b, linear in models:
                pred = estimates(a, b, linear, u[:, 3:], p[index, 0], obs[index, w, 0], obs[index, wrong, 0])
                scores = torch.stack([measures(v, y[:, w, 3:, -1], u[:, 3:]) for v in pred.values()])
                out.append(torch.stack([scores[:, group == i].mean(1) for i in range(8)]))
        values = torch.stack(out).reshape(len(worlds), len(SEEDS), 8, len(pred), 4)
        assert torch.isfinite(values).all()
        results[subset] = {k: v.numpy() for k, v in zip(pred.keys(), values.unbind(3), strict=True)}
    return results, len(qi)


def report(values):
    ans = summarize(values)
    for k, table in values.items():
        for key in ("original", "linear", "normalized_match", "full_match"):
            delta = (table[key]-table["memory"]).mean((0, 1))
            ans[k]["advantage_of_memory"][key] = contrast(delta)
    return ans


def verify_draw(root):
    """Read the sampling lineage from the saved calls, independently of folder names."""
    audit = root / "praxis-audit-14498238"
    if not audit.exists():
        audit = root / "audit"
    identities = set()
    initial_jobs = ("14322742", "14325324", "14368088", "14368088")
    for name in TASKS:
        for seed in range(2200, 2208):
            with np.load(audit / f"{name}-{seed}.npz", allow_pickle=False) as r:
                meta = json.loads(r["metadata"].item())
                if not meta["passed"] or meta["maximum_error"] != 0. or meta["scene"] != seed:
                    raise ValueError("Incomplete replay")
                np.testing.assert_array_equal(r["seed"], seed*1000 + meta["offset"] + r["call"])
                if not 0 <= r["call"].max() < 101:
                    raise ValueError("Overlapping sampler seeds")
                offset = meta["offset"]
                expected = {0: initial_jobs[(seed-2200)//2], 101: "14498071"}.get(offset)
                if str(meta["job"]) != expected or meta["split"] != "eval" or meta["task"] != name:
                    raise ValueError("Unexpected job, task, or split for sampler seed")
                identities.add((str(meta["job"]), offset))
    if len({offset for job, offset in identities}) != 1:
        raise ValueError("Mixed sampler draws")
    return sorted(identities)


@torch.no_grad()
def score(support, evaluation, folder, new, output):
    src, dst = verify_draw(support), verify_draw(evaluation)
    if src != [("14322742", 0), ("14325324", 0), ("14368088", 0)] or (
            dst != src and dst != [("14498071", 101)]):
        raise ValueError("Unexpected sampler identities")
    output.mkdir(parents=True, exist_ok=True)
    panel = {"fields": FIELDS, "paired_scenes": 8, "unit": "mm", "seeds": list(SEEDS),
             "support": "first source movement on original draw, different task and layout",
             "target": "original" if src == dst else "resampled",
             "source_job_offset": src, "target_job_offset": dst, "seed_blocks": 4,
             "intervals": "Descriptive percentile ranges from all 256 block resamples"}
    data = []
    for source, target in (TASKS, TASKS[::-1]):
        results, size = direction(support, evaluation, folder, new, source, target)
        panel[target] = report(results)
        panel[target]["target_windows"] = size
        data.append(results)
    merged = {c: {k: (v+data[1][c][k])/2 for k, v in table.items()} for c, table in data[0].items()}
    panel["overall"] = report(merged)
    (output / "comparison.json").write_text(json.dumps(panel, indent=2, allow_nan=False)+"\n")
    np.savez_compressed(output / "effects_by_scene.npz", **{
        f"d{i}_{c}_{k}": v for i, a in enumerate(data) for c, t in a.items() for k, v in t.items()})
    for c in merged:
        print(c, {k: np.round(v, 4).tolist() for k, v in panel["overall"][c]["means_mm"].items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("original", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--target", type=Path)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--train-linear", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.train:
        train(args.root, args.weights)
    if args.train or args.train_linear:
        train(args.root, args.weights, linear=True)
    score(args.root, args.target or args.root, args.original, args.weights, args.output)
