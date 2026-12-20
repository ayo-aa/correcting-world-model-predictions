"""Score frozen timing rules on physical branches from 16 held-out tasks.

Compute scores without access to the destination object poses, outcomes or
delays. The model receives only the source command, three observed positions
and the requested target commands. Outcomes enter the evaluator afterwards.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import torch

from learned_response import H, READ, SEEDS, TASKS, signature, MotionCorrection
from shared_timing import SharedTiming, LinearTiming
from timing_transfer import NEW_TASKS, DELAYS, LEADS, SAMPLE_HASH, split, sha

METHODS = ("last", "prior", "original", "shared", "linear", "direct",
           "held_shared", "held_linear", "scale_only", "held_only")
METRICS = ("endpoint_error_mm", "pairwise_effect_error_mm", "oracle_choice_regret_mm",
           "hand_path_deviation_mm", "hand_final_deviation_mm",
           "object_path_deviation_mm", "object_final_deviation_mm",
           "task_event_by_12", "early_failure", "solver_error")


def task_wins(candidate, reference, tolerance=1.e-6):
    """Count strict improvements across tasks in each metric's own direction."""
    if candidate.shape != reference.shape or candidate.ndim != 2 or candidate.shape[1] != len(METRICS):
        raise ValueError("Expected one row per task and one column per metric")
    benefit = np.where(np.asarray(METRICS) == "task_event_by_12", 1., -1.)
    return (benefit * (candidate - reference) > tolerance).sum(0).tolist()


def features(cmd, sensor, held=True, adjust_scale=True):
    # Supply candidate positions in the same order as the original signature.
    idx = torch.tensor(READ)[:, None] - torch.arange(H+1)[None]
    z = torch.cat((torch.zeros_like(cmd[:, :1]), cmd), 1)
    padded = z[:, idx.clamp(min=0)]
    first = z[:, idx.clamp(min=1)]
    denom_src = first if adjust_scale else padded
    length = (denom_src[:, :, :1]-denom_src).norm(dim=-1).amax(-1, keepdim=True).clamp(min=1.)
    positions = first if held else padded
    return ((positions-sensor[:, :, None]).norm(dim=-1)/length).clamp(max=4.).flatten(1)


def filters(original, shared, linear, cmd, sensor):
    z = signature(cmd, sensor)
    torch.testing.assert_close(features(cmd, sensor, False, False), z)
    aligned = features(cmd, sensor)
    # original.base counts from the final command backwards, with the origin
    # in entry 0. Move it to the last slot to express weights in age order.
    base = original.base.expand(len(cmd), -1)
    onehot = torch.eye(H+1)
    lags = torch.arange(H)
    idx = (torch.tensor(READ)[None]-1-lags[:, None]).clamp(min=0)
    raw = (cmd[:, idx]-sensor[:, None]).square().sum((-1, -2)).argmin(-1)
    logits = (base+original.adapt(z)).roll(-1, -1)
    values = [onehot[0].expand(len(cmd), -1), base.roll(-1, -1).softmax(-1), logits.softmax(-1),
              shared.logits(z).softmax(-1), linear.logits(z).softmax(-1), onehot[raw],
              shared.logits(aligned).softmax(-1), linear.logits(aligned).softmax(-1),
              shared.logits(features(cmd, sensor, False, True)).softmax(-1),
              shared.logits(features(cmd, sensor, True, False)).softmax(-1)]
    return torch.stack(values, 0)


def read_set(root, original=None):
    cases = json.loads((root / "protocol.json").read_text())
    assert cases["source"] == sha(Path(__file__).with_name("timing_transfer.py"))
    assert cases["reference"] == SAMPLE_HASH and tuple(cases["tasks"]) == NEW_TASKS
    assert tuple(cases["delays"]) == DELAYS and tuple(cases["leads"]) == LEADS
    result = []
    for name in NEW_TASKS:
        for scene in split.SEEDS:
            for call in split.CALLS:
                path = root / "target" / f"{name}-{scene}-{call}.npz"
                with np.load(path, allow_pickle=False) as z:
                    a = {k: z[k] for k in z.files}
                assert (str(a["task"]), int(a["scene"]), int(a["call"])) == (name, scene, call)
                assert tuple(a["delays"]) == DELAYS and tuple(a["leads"]) == LEADS
                assert np.unique(a["commands"].reshape(4, -1), axis=0).shape[0] == 4
                np.testing.assert_array_equal(a["cells"], [(j, 0) for j in range(4)]+[(0, i) for i in LEADS[1:]])
                if original is not None:
                    assert sha(original / path.name) == str(a["source"])
                result.append(a)
    assert len(result) == cases["cases"] == 96
    return result


def tensor(x):
    return torch.from_numpy(np.stack(x)).float()


def evaluate_predictions(cmd, actual, weights):
    # weights are M methods x S supports x 13 ages. The 13th age is zero
    # displacement. cmd and actual use the exact same local reference frame.
    pred = torch.einsum("msa,nqad->msnqd", weights[..., :H], cmd.flip(-2))
    errors = pred-actual
    endpoint = errors.norm(dim=-1).mean(-1)
    i, j = torch.triu_indices(4, 4, offset=1)
    effect = (errors[..., i, :]-errors[..., j, :]).norm(dim=-1).mean(-1)
    # Four possible goals are the four command endpoints. Tie-average costs.
    target = cmd[:, :, -1, :]
    measured = (actual[:, None]-target[:, :, None]).norm(dim=-1)
    distances = (pred[..., None, :, :]-target[:, :, None]).norm(dim=-1)
    best = (distances == distances.amin(-1, keepdim=True)).float()
    selected = (measured*best).sum(-1)/best.sum(-1)
    regret = (selected-measured.amin(-1)).mean(-1)
    return torch.stack((endpoint, effect, regret), -1)


def reference_scores(rows):
    # Outcomes of action timing interventions, available only for scoring.
    table = []
    for a in rows:
        indices = [0]+list(range(4, 4+len(LEADS)-1))
        def difference(name):
            values = a[name][:, indices]
            shift = np.linalg.norm(values-values[0, 0], axis=-1)*1000.
            return shift.reshape(len(DELAYS), len(LEADS), H, -1).mean(-1)
        hand, objects = difference("hand"), difference("xyz")
        flags = a["status"][:, indices]
        table.append(np.stack((hand.mean(-1), hand[..., -1], objects.mean(-1), objects[..., -1],
                               flags[..., 0].max(-1), flags[..., 1].max(-1),
                               (flags[..., 2:4] > 0).any((-2, -1)).astype(float)), -1))
    return tensor(table)


def evaluate_control(weights, branches):
    # Advance the original arm command by the most likely inferred integer
    # delay. Preserve the original gripper requests. Never select by outcome.
    lead = weights.argmax(-1).clamp(max=max(LEADS))
    chosen = branches[torch.arange(len(branches)), lead[:, :, None]]
    return lead, chosen


def load_support(root, name):
    rows = []
    for scene in range(2200, 2208):
        with np.load(root / "support" / f"{name}-{scene}.npz", allow_pickle=False) as z:
            assert (str(z["task"]), int(z["scene"])) == (name, scene)
            assert tuple(z["delays"]) == DELAYS and tuple(z["taps"]) == READ
            rows.append((1000*(z["commands"][:, :3]-z["start"]), 1000*(z["observed"]-z["start"])))
    return tuple(tensor(col) for col in zip(*rows, strict=True))


def load_frozen(folder, source, seed):
    result = []
    for name, cls, prefix in (("transfer", MotionCorrection, ""), ("timing-weights", SharedTiming, ""),
                              ("timing-weights", LinearTiming, "linear-")):
        path = folder / name / f"{prefix}{source}-{seed}.pt"
        model = cls()
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        result.append(model.eval().requires_grad_(False))
    return result


@torch.no_grad()
def score(root, folder, output, original=None):
    rows = read_set(root, original)
    requested = tensor([1000*(r["commands"][:, :H, :3]-r["start"]) for r in rows])
    hand = tensor([1000*(r["hand"][:, :4, -1]-r["start"]) for r in rows])
    branches = reference_scores(rows)
    results, leads = [], []
    for name in TASKS:
        p, observations = load_support(root, name)
        for seed in SEEDS:
            models = load_frozen(folder, name, seed)
            table, chosen = [], []
            for w in range(len(DELAYS)):
                coeff = filters(*models, p, observations[:, w])
                scores = evaluate_predictions(requested, hand[:, w], coeff)
                lead, matched = evaluate_control(coeff, branches[:, w])
                table.append(torch.cat((scores, matched), -1))
                chosen.append(lead)
            results.append(torch.stack(table))
            leads.append(torch.stack(chosen))
    measurements = torch.stack(results).numpy().astype(float)
    selected = torch.stack(leads).numpy()
    assert measurements.shape == (6, 5, len(METHODS), 8, 96, len(METRICS)) and np.isfinite(measurements).all()
    assert (measurements[..., :7] > -1.e-5).all()
    taskwise = measurements.mean((0, 3)).reshape(5, len(METHODS), 16, 6, len(METRICS)).mean(3)
    spec = dict(fields=METRICS, tasks=NEW_TASKS, sources=TASKS, seeds=SEEDS, delay_ticks=DELAYS,
                methods=METHODS, per_task_states=6, cases=len(rows),
                experiment="Evaluate saved proposals and corrections against a nominal physical reference",
                source_jobs=sorted({str(r["job"]) for r in rows}),
                interpretation="Action metrics describe response fidelity to a saved nominal trajectory.",
                scope="The first three metrics use all four proposals. Control uses the first proposal only.",
                unit="mm for errors and deviations, fractions for event flags", metrics={})
    for w, d in enumerate(DELAYS):
        stats = {}
        for j, method in enumerate(METHODS):
            a = taskwise[w, j]
            choices = selected[:, w, j].reshape(-1)
            stats[method] = dict(mean=dict(zip(METRICS, a.mean(0).tolist(), strict=True)),
                better_than_direct=task_wins(a, taskwise[w, METHODS.index("direct")]),
                better_than_uncorrected=task_wins(a, taskwise[w, 0]),
                picked_lead=np.bincount(choices, minlength=len(LEADS)).tolist())
        spec["metrics"][str(d)] = stats
        print("delay", d, "predictions", np.round(taskwise[w, :, :, 0].mean(1), 3),
              "hand/object", np.round(taskwise[w, [0, 3, 5, 6], :, 3:7].mean(1), 4).tolist(), flush=True)
    output.mkdir(parents=True, exist_ok=True)
    (output / "comparison.json").write_text(json.dumps(spec, indent=2, allow_nan=False)+"\n")
    np.savez_compressed(output / "paired.npz", metrics=measurements, leads=selected, taskwise=taskwise,
                        methods=METHODS, fields=METRICS, tasks=NEW_TASKS, delays=DELAYS,
                        outcomes=branches.numpy(),
                        task=[str(r["task"]) for r in rows], scene=[int(r["scene"]) for r in rows],
                        call=[int(r["call"]) for r in rows])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--original", type=Path)
    torch.set_num_threads(1)
    score(**vars(p.parse_args()))
