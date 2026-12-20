"""Count local opportunities to finish and check the scope of the apparent gain."""
from pathlib import Path
import argparse
import json

import numpy as np

from continuation_data import check, visible
from continuation_learning import rules
from continuation_score import METRICS, protocol
from response_data import subset
from response_score import stable_mix, weighted


def summarize(p, v):
    for k in ("task", "scene", "cell", "call", "body"):
        np.testing.assert_array_equal(v[k], p[k])
    np.testing.assert_array_equal(v["metrics"], METRICS)
    goal = np.asarray(v["goals"])
    assert goal.shape == (len(p["task"]), 7, 3)
    r = rules(visible(p))["gated"]
    delta = np.linalg.norm(r-p["displacement"], axis=-1)
    s = p["flags"][:, :, 1]
    new = s[:, 13] & ~s[:, 0]
    vertical = p["displacement"][:, 13, 2]-p["displacement"][:, 0, 2]
    idx = v["scores_gated"][0]
    np.testing.assert_allclose(idx[:, METRICS.index("original")], delta[:, 0])
    both = (p["contact"][:, 0, 0] & 7) == 3
    groups = {"suspended": both, "others": ~both, "all": np.ones_like(both)}
    groups.update({str(k): p["task"] == k for k in np.unique(p["task"])})
    w = stable_mix(p["task"], p["scene"], len(p["task"]))
    out = {}
    for k, mask in groups.items():
        if not mask.any():
            continue
        gain = mask & new
        a = mask & (delta[:, 0] < 3.)
        weights = w[mask]/w[mask].sum()
        out[k] = dict(total=int(mask.sum()), original_under3=int(a.sum()),
                      large_effect_error=int((a & (idx[:, METRICS.index("effect")] > 20.)).sum()),
                      any_large_error=int((a & (delta[:, 1:].max(1) > 20.)).sum()),
                      original_hits=int(s[mask, 0].sum()), possible=int(s[mask].any(1).sum()),
                      open_x_hits=int(s[mask, 13].sum()), opening_by_axis=s[mask, 13:19].sum(0).tolist(),
                      extra=int(gain.sum()), extra_episodes=len(set(zip(p["task"][gain], p["scene"][gain]))),
                      below_without_hit=int((mask & ~s[:, 13] & (vertical < -20.)).sum()),
                      failures=int(p["flags"][mask, :, 0].sum()))
        for name in ("native-history", "one-history", "panel-history", "panel-error"):
            score = weighted(v["scores_"+name].mean(0)[mask], weights)
            out[k][name] = dict(zip(METRICS, score.tolist()))
    return out


def run(root, phase):
    protocol(root)
    held = phase == "held"
    with np.load(root/("cross.npz" if held else "archive.npz"), allow_pickle=False) as f:
        trials = dict(f)
    check(trials, not held)
    q = subset(trials, trials["split"] == ("held" if held else "eval"))
    with np.load(root/phase/"decisions.npz", allow_pickle=False) as v:
        data = summarize(q, dict(v))
    print(json.dumps({k: v for k, v in data["all"].items() if not isinstance(v, dict)}))
    (root/phase/"opportunities.json").write_text(json.dumps(data, indent=1, allow_nan=False)+"\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("phase", choices=("source", "held"))
    opt = ap.parse_args()
    run(opt.root, opt.phase)
