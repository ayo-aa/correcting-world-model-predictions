"""Score early re-encoded forecasts on the 88 fixed H100 histories."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from reliability_capture import sha
from reliability_early import plan as raw_plan, summarize
from reliability_encoder import STARTS, MEASURES

FILES = ("reliability_encoder.py", "cpu_praxis.py", "decoder_timing.py", "reliability_capture.py")


def plan(root):
    out = root/"reliability-analysis"
    sig = "".join(sha(Path(__file__).with_name(k)) for k in FILES)
    enc = hashlib.sha256(sig.encode()).hexdigest()
    spec = dict(parent=raw_plan(root), encoder=enc, analysis=sha(Path(__file__)),
                clip="17 RGB frames per first, second and third proposal. Pre-command timing.",
                source="Re-encode every forecast and observation from an empty causal cache.",
                scoring="Mean squared discrepancy in the four noninitial latent bins. "
                        "Log1p transform and standardize within each task and call before averaging the three.",
                primary="Rank eventual failure by encoded discrepancy. Same cohorts and resampling as RGB.",
                tests=["All five latent bins.", "Repeated first frame versus actual.", "Forecast versus repeated first frame."],
                numerics="Record separate CPU float16 checks on each of the first two processed episodes.",
                scope="The measurement estimates discrepancy between re-encoded videos. "
                      "The original generated latent was discarded.")
    path = out/"latent-plan.json"
    content = json.dumps(spec, sort_keys=True, indent=2)+"\n"
    if path.exists() and path.read_text() != content:
        raise ValueError("Scoring protocol changed")
    if not path.exists():
        path.write_text(content)
    return sha(path), enc


def compute(z, start):
    """Input dimensions are task, layout, call, method, latent time."""
    if (z.ndim != 5 or z.shape[2:] != (3, 3, 5) or not np.isfinite(z).all()
            or (z < 0).any() or start not in (0, 1)):
        raise ValueError("Expected three clips and five latent bins")
    x = np.log1p(z[..., start:].mean(-1))
    w = (x-x.mean(1, keepdims=True))/x.std(1, keepdims=True).clip(1.e-10)
    return dict(zip(MEASURES, w.mean(2).transpose(2, 0, 1), strict=True))


def report(root):
    protocol, expected = plan(root)
    out = root/"reliability-analysis"
    with np.load(out/"early.npz", allow_pickle=False) as f:
        tasks, scenes, failure = f["tasks"], f["scenes"], f["failure"]
        raw = f["loss_both"]
        assert str(f["spec"]) == raw_plan(root)
    assert failure.shape == (len(tasks), len(scenes)) == (2, 44)
    data = np.empty(failure.shape+(3, 3, 5))
    checks = {}
    for (i, j) in np.ndindex(failure.shape):
        name = f"{tasks[i]}-{scenes[j]}"
        path = root/"encoded"/(name+".npz")
        with np.load(path, allow_pickle=False) as f:
            if str(f["code"]) != expected or str(f["name"]) != name:
                raise ValueError("Incompatible computation")
            if str(f["parent"]) != sha(root/"reliability"/path.name):
                raise ValueError("Incompatible RGB source")
            np.testing.assert_array_equal(f["methods"], MEASURES)
            np.testing.assert_array_equal(f["starts"], STARTS)
            if f["score"].shape != data.shape[2:]:
                raise ValueError("Incomplete clip")
            data[i, j] = f["score"]
            if f["controls"].size:
                ref, diff = f["controls"][0]
                checks[name] = dict(bf16=f["score"][0, :, 1:].mean(-1).tolist(),
                                    fp16=ref[:, 1:].mean(-1).tolist(),
                                    precision_mse=diff[:, 1:].mean(-1).tolist())
    if len(checks) < 2:
        raise ValueError("Missing float16 comparison")
    scores = {k+"_both": v for k, v in compute(data, 1).items()}
    scores["including_first"] = compute(data, 0)["loss"]
    scores["rgb"] = raw
    results = summarize(scores, failure)
    summary = dict(protocol=protocol, statistics=results, precision=checks)
    np.savez_compressed(out/"latent.npz", tasks=tasks, scenes=scenes, score=data, failure=failure,
                        protocol=protocol, **scores)
    (out/"latent.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    for k, v in results.items():
        print(k, np.round([v["auc"], *v["interval"], v["p"]], 4), v["quartiles"])
    print(checks)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--plan", action="store_true")
    args = p.parse_args()
    print(plan(args.root))
    if not args.plan:
        report(args.root)
