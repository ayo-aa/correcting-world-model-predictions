"""Choose a stored motion and recover its arm delay from direct or predicted paths."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from collect_response import sha
from compare_feedback import Past, lag_fit, load_model
from physical_gru import features, update
from timing_support import DELAYS, INPUTS, load, indices, sample

SEED = 62147
GRUS = ("physical-gru-14537767","physical-gru-14537776-2718","physical-gru-14537776-3141")


def requests(x):
    past, h, _, _, _, u = x
    poses = torch.cat((past[..., :3], u[..., :3]), 1)
    m, n = past.shape[1], u.shape[1]
    return torch.stack([(poses[:,m-d:m-d+n] - h[:,-1:,:3]) * 20. for d in DELAYS], 1)


def direct(x, hand, sparse=False):
    error = requests(x) - hand[:, None, :, :3]
    if sparse:
        error = error[:, :, 2::3]
    return error.square().mean((2,3)).argmin(1)


def probes(a, models):
    """Score candidate information before accessing any response field."""
    x = tuple(torch.as_tensor(a[k],dtype=torch.float32) for k in INPUTS)
    f = features(x)
    scores = []
    for model in models:
        _, basis = model.arm_response(f, x[4])
        blank = torch.zeros_like(basis[...,0])
        _, cov = update(basis, blank, torch.ones_like(blank))
        sign, logdet = torch.linalg.slogdet(cov.double())
        assert (sign > 0).all() and torch.isfinite(logdet).all()
        scores.append(-logdet)
    return torch.stack(scores).mean(0).numpy()


def options(a, models):
    by = indices(a)
    score = probes(a, models)
    by["learned"] = np.array([rows[score[rows].argmax()] for rows in by["uniform"]])
    n = len(a["scene"])
    eye = np.eye(n, dtype=np.float64)
    result = {}
    for name, ids in by.items():
        if name == "uniform":
            result[name] = np.stack([eye[rows].mean(0) for rows in ids])
        else:
            result[name] = eye[ids]
        np.testing.assert_allclose(result[name].sum(1), 1.)
    return result, score


class TimingDecoder:
    """Apply a latent arm state to a common set of request prefixes."""
    def __init__(self, bank, models):
        # No realized motion from the reference bank enters this calculation.
        x = tuple(bank.data[k] if k != "requested" else bank.data[k][:,0] for k in INPUTS)
        self.dictionary = requests(x)
        assert self.dictionary.shape == (7, 5, 12, 3)
        self.base, self.basis = zip(*(m.arm_response(features(x), x[4]) for m in models))

    def decode(self, codes):
        paths = []
        for b, w, code in zip(self.base, self.basis, codes, strict=True):
            paths.append(b[None,:,:,:3] + torch.einsum("qtij,bj->bqti",w[:,:,:3],code))
        mean = torch.stack(paths).mean(0)
        errors = (mean[:, :, None] - self.dictionary[None]).square().mean((1,3,4))
        return errors.argmin(1), errors


def estimates(x, measured, models, decode):
    hand, _ = measured
    exact = direct(x, hand)
    assert torch.equal(lag_fit(x, measured), exact)
    codes = [m.observe(x, measured)[0] for m in models]
    forecast, scores = decode.decode(codes)
    empty = decode.decode([torch.zeros_like(v) for v in codes])[0]
    assert len(empty.unique()) == 1
    return dict(direct=exact, sparse=direct(x, hand, True), recurrent=forecast,
                cleared=empty), scores, torch.stack(codes,1)


def calibration_rows(runs, models):
    """Diagnostic affine map learned only on the earlier training task panel."""
    from transition_panel import load_panel, predictor_inputs, realized
    meta, panel = load_panel([runs/"response-fit-v2",runs/"response-aug-v3"],["train"])
    # The first three groups use nominal friction and delays 0, 2, 4.
    data = {k:torch.as_tensor(x,dtype=torch.float32) for k,x in panel.items()}
    seen = set()
    keep = []
    for j, item in enumerate(meta):
        if item[4] not in seen:
            keep.append(j)
            seen.add(item[4])
    rows = torch.tensor(keep).repeat_interleave(3)
    d = torch.arange(3).repeat(len(keep))
    a = torch.zeros_like(rows)
    feats = []
    for indices in torch.arange(len(rows)).split(192):
        x = predictor_inputs(data, rows[indices], a[indices])
        y = realized(data, rows[indices], d[indices], a[indices])
        feats.append(torch.stack([m.observe(x,y)[0] for m in models], 1))
    codes = torch.cat(feats).flatten(1).double()
    center = codes.mean(0)
    scale = codes.std(0).clamp_min(1.e-6)
    norm = (codes-center) / scale
    target = d.double() * 2. - 2.
    w = torch.linalg.solve(norm.T @ norm + torch.eye(norm.shape[1], dtype=torch.double),
                           norm.T @ target)
    return dict(scale=scale, center=center, weights=w, rows=len(keep))


def readout(codes, fit):
    normalized = (codes.flatten(1).double()-fit["center"]) / fit["scale"]
    return (2.+normalized @ fit["weights"]).round().clamp(0,4).long()


def counts(sample_weights, predictions):
    """Preserve each source layout as one unit under uniform selection."""
    n = predictions.shape[0]
    assert predictions.shape[:2] == (n, len(DELAYS))
    expanded = predictions.reshape(n,len(DELAYS),-1)
    p = np.eye(len(DELAYS))[expanded].mean(axis=2)
    return np.einsum("sm,mda->sda", sample_weights, p)


@torch.inference_mode()
def run(runs, out):
    torch.set_num_threads(2)
    fit = [load_model(runs/k) for k in GRUS]
    assert [(kind,seed) for _,kind,seed in fit] == [("gru",k) for k in (1729,2718,3141)]
    models = [m for m,_,_ in fit]
    a = load(runs/"lag-support-v1")
    assert len(np.unique(a["scene"])) == 24
    w, info_gain = options(a, models)
    dec = TimingDecoder(Past(runs/"response-support-v1","cpu"), models)
    calib = calibration_rows(runs, models)
    xx, yy = sample(a, np.arange(len(a["tick"]))[:,None], np.arange(len(DELAYS)))
    generator = torch.Generator().manual_seed(SEED)
    saved = dict(layout=np.unique(a["scene"]), tick=a["tick"], scene=a["scene"],
                 requested_separation=a["score_mm"], log_det=info_gain)
    saved.update({"selection_"+name:matrix for name,matrix in w.items()})
    report = {}
    for j in range(17):
        # Noise affects observed displacements, retaining the measured start.
        h = yy[0].clone()
        if j:
            h[..., :3] += .02 * torch.randn(h[..., :3].shape, generator=generator)
        outputs, error, codes = estimates(xx, (h,yy[1]), models, dec)
        outputs["readout"] = readout(codes, calib)
        if j == 0:
            saved["latent"] = codes.numpy()
            saved["path_scores"] = error.numpy()
        for method, pred in outputs.items():
            report.setdefault(method, []).append(pred.numpy().reshape(-1,5))
    stats = {}
    for method, samples in report.items():
        saved["decoded_"+method] = np.stack(samples, axis=-1)
        for name, arr in (("exact",samples[0]), ("noise", np.stack(samples[1:],axis=-1))):
            for key, weights in w.items():
                p = counts(weights,arr)
                assert p.shape == (24, 5, 5)
                np.testing.assert_allclose(p.sum(2),1.)
                tag = "_".join((name,method,key))
                saved["policy_"+tag] = p
                correct = p.diagonal(axis1=1,axis2=2)
                diff = np.arange(5)[:,None] - np.arange(5)
                stats[tag] = dict(correct=correct.sum(0).tolist(), total=float(correct.sum()),
                                  mae=float((p*np.abs(diff)).sum(2).mean()))
            print(name,method,*[round(stats["_".join((name,method,k))]["total"],2) for k in w])
    out.mkdir(exist_ok=False)
    np.savez_compressed(out/"choices.npz", **saved)
    panels = (*GRUS, "lag-support-v1","response-support-v1","response-fit-v2","response-aug-v3")
    header = dict(sources={k:sha(runs/k/"complete.json") for k in panels}, seed=SEED,
                  code={k:sha(Path(__file__).with_name(k)) for k in (
                  "timing_memory.py","timing_support.py","TIMING_REUSE.md","compare_feedback.py",
                  "transition_panel.py","physical_gru.py","response_design.py")},
                  generated=sha(out/"choices.npz"), rows=calib["rows"], options=list(w), scores=stats)
    (out/"complete.json").write_text(json.dumps(header,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs",type=Path)
    parser.add_argument("out",type=Path)
    run(**vars(parser.parse_args()))
