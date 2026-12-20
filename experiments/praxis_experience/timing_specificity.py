"""Separate nominal timing alignment from a displacement of the entire arm path.

This sensitivity analysis follows the recorded-video pilot. A phase change
leaves the first and last targets fixed. Regress both the observed contrast
and its target on per-axis offsets and trends, then evaluate the residuals.
For the model's own forecast the same analysis is fixed before reading data.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from timing_probe import phases, M, CONDITIONS
from timing_score import read, digest
from native_tempo import PILOTS, HELD, CELLS
from native_tempo_score import process

METHODS = ("full", "center", "linear", "anchors", "velocity")
TIME = np.linspace(-1., 1., M)


def adjust(y, mode):
    if y.shape != (M, 3):
        raise ValueError("A three-coordinate trajectory is required")
    if mode == "full":
        return y
    if mode == "center":
        return y-y.mean(0)
    if mode == "linear":
        slope = np.einsum("i,ij->j", TIME, y)/np.sum(TIME**2)
        return y-y.mean(0)-TIME[:, None]*slope
    if mode == "anchors":
        return y-np.linspace(y[0], y[-1], M)
    if mode == "velocity":
        return np.diff(y, axis=0)
    raise ValueError(mode)


def target(u, smooth):
    if smooth:
        t = np.arange(M)
        step = 2.*np.sin(np.pi*t/(M-1.))**2
        def evaluate(time):
            return np.stack([np.interp(time, t, col) for col in u.T], axis=1)
        return evaluate(t+step)-evaluate(t-step)
    k, l = phases()
    return u[k]-u[l]


def stats(response, sham, goal, mode):
    raw, control, expectation = [adjust(x, mode) for x in (response, sham, goal)]
    energy = float(np.sum(expectation**2))
    if energy < 1.e-12:
        raise ValueError("The reference trajectory has negligible variation")
    def coeff(y):
        return float(np.sum(y*expectation)/energy)
    def mm(y):
        return 1000.*float(np.sqrt(np.sum(y**2, axis=1).mean()))
    return dict(phase=coeff(raw), control=coeff(control), net=coeff(raw-control),
        target_mm=mm(expectation), response_mm=mm(raw), control_mm=mm(control),
        transverse_mm=mm(raw-coeff(raw)*expectation), residual_mm=mm(raw-expectation),
        endpoint_mm=1000.*float(np.linalg.norm(response[-1])),
        initial_mm=1000.*float(np.linalg.norm(response[0])),
        control_endpoint_mm=1000.*float(np.linalg.norm(sham[-1])),
        control_initial_mm=1000.*float(np.linalg.norm(sham[0])))


def collect(path, kind):
    if kind == "recorded":
        record = read(path)
        if not record["complete"] or not record["exact_repeat"]:
            raise ValueError("Incomplete or invalid recorded-video test")
        names = CONDITIONS
        indices = [names.index(k) for k in ("earlier", "later", "null_earlier", "null_later")]
        check = record["request_net"]
    else:
        record = process(path)
        if not record["complete"]:
            raise ValueError("Incomplete native comparison")
        alt = "sham" if kind == "first" else "final_sham"
        indices = [CELLS.index(k+"_"+s) for k in (kind, alt) for s in ("plus", "minus")]
        check = record["cpu"][kind+"_net"]
    with np.load(path, allow_pickle=False) as f:
        x = f["commands"][:, :, :3].astype(float)
        h = f["reference"][:, :3].astype(float)
    a, b, c, d = x[indices]
    row = {}
    for name, ref in (("h100", h), ("cpu", x[0])):
        for smooth in (False, True):
            goal = target(ref, smooth)
            row[name+("_smooth" if smooth else "")] = {
                k: stats(a-b, c-d, goal, k) for k in METHODS}
    primary = "h100" if kind == "recorded" else "cpu"
    np.testing.assert_allclose(row[primary]["full"]["net"], check, atol=2.e-6, rtol=1.e-5)
    return row


def aggregate(data):
    rows = list(data.values())
    def calculate(z):
        result = {k: float(np.mean([r[k] for r in z])) for k in z[0]}
        result["positive"] = sum(r["net"] > 0 for r in z)
        result["pooled"] = float(np.average([r["net"] for r in z], weights=[r["target_mm"]**2 for r in z]))
        return result
    return {ref: {mode: calculate([r[ref][mode] for r in rows]) for mode in METHODS} for ref in rows[0]}


def main(root, out, kind, held):
    if held and kind == "recorded":
        raise ValueError("The privileged intervention is a pilot only")
    folder = root/("timing" if kind == "recorded" else "native-tempo")
    data = {k: collect(folder/(k+".npz"), kind) for k in (HELD if held else PILOTS)}
    summary = aggregate(data)
    result = dict(kind=kind, scope="held" if held else "pilot", code=digest(__file__), summary=summary, observations=data)
    out.mkdir(exist_ok=True, parents=True)
    name = out/(kind+"-"+result["scope"]+".json")
    name.write_text(json.dumps(result, allow_nan=False, indent=2)+"\n")
    for ref in summary:
        print(ref, " ".join(f"{k}={v['net']:.4f}" for k, v in summary[ref].items()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--kind", choices=("first", "final", "recorded"), default="recorded")
    p.add_argument("--held", action="store_true")
    a = p.parse_args()
    main(a.root, a.out, a.kind, a.held)
