"""Reconstruct each slot assignment and probability from the original sensor stream."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import logsumexp

import bounded_inputs as bi
import bounded_store as bs
import bounded_stream as ds
import joint_match as match
import joint_model as jm
from collect_response import sha


def run(archive):
    torch.set_num_threads(1)
    start = time.perf_counter()
    bs.sealed(archive)
    d, entries = ds.assignments(archive / "runs")
    info = json.loads((archive / "runs/bounded-stream-v1/complete.json").read_text())
    raw = {
        name: np.full((ds.BLOCKS, n, 13, 7), np.nan)
        for name, n in [("write", 22), ("query", ds.Q)]
    }
    u = {name: a.copy() for name, a in raw.items()}
    seen = {name: np.zeros(a.shape[:2], int) for name, a in raw.items()}
    for (name, row, ids), record in zip(entries, info["rows"], strict=True):
        file = archive / "runs/bounded-stream-v1" / record["file"]
        assert (
            sha(file) == record["sha"]
            and row["file"] == record["file"]
            and row["sha"] == record["source"]
        )
        with np.load(file) as z:
            np.testing.assert_array_equal(z["ids"], ids)
            for j, (b, t) in enumerate(ids):
                u[name][b, t] = z["command"]
                raw[name][b, t] = z["observed"][j]
                seen[name][b, t] += 1
    assert all((a == 1).all() for a in seen.values())
    noise = np.random.default_rng(19707423).normal(0, 0.001, (648, 20, 13, 7))
    noise[:, :, 0] = 0
    cmd = np.empty((1296, 20, 13, 7))
    y = cmd.copy()
    for b in range(648):
        for h in range(2):
            positions = list(np.flatnonzero(d["key"][b] == d["target"][b]))
            assert positions == list(d["pos"][b]) and len(positions) == 2
            for t in range(20):
                original_index = (
                    20 + positions.index(t) if h == 1 and t in positions else t
                )
                cmd[2 * b + h, t] = u["write"][b, original_index]
                y[2 * b + h, t] = raw["write"][b, original_index] + noise[b, t]
            np.testing.assert_array_equal(cmd[2 * b], cmd[2 * b + h])
    a, b, _ = bi.load(archive, "write")
    np.testing.assert_array_equal(a.reshape(cmd.shape), cmd)
    np.testing.assert_array_equal(b.reshape(y.shape), y)
    # Original pretrained observer and exactly the three locked matcher weights.
    enc = jm.infer(jm.load(archive / "fit-joint-cpu", "gru"), cmd, y).astype(float)
    nets = match.load(archive, archive / "fit-match-v2")
    assert len(nets) == 3
    values = np.zeros((1296, 8, 2, 7))
    counts = np.zeros((1296, 8), int)
    times = np.full((1296, 8), -1, int)
    merges = 0
    for t in range(20):
        if t:
            width = min(t, 8)
            logits = match.log_ratio(nets, cmd[:, t], y[:, t], values[:, :width])
        for row in range(1296):
            occupied = [s for s in range(8) if counts[row, s] > 0]
            chosen = None
            if t:
                logs = [
                    float(logits[row, s]) - np.log(len(occupied)) for s in occupied
                ] + [0.0]
                probs = np.exp(np.array(logs) - logsumexp(logs))
                if probs[-1] < 0.5:
                    chosen = occupied[int(np.argmax(probs[:-1]))]
            if chosen is None:
                chosen = min(
                    range(8), key=lambda s: (int(counts[row, s]), int(times[row, s]), s)
                )
                counts[row, chosen] = 1
            else:
                counts[row, chosen] += 1
                merges += 1
            times[row, chosen] = t
            values[row, chosen] = enc[row, t]
        print("scalar step", t + 1, flush=True)
    saved = bs.reload(archive / "bounded-keys-v2", "learned")
    for ours, theirs in zip((values, counts, times), saved, strict=True):
        np.testing.assert_array_equal(ours, theirs)
    for rule in ("fifo", "archive", "reservoir"):
        a, c, t = bs.reload(archive / "bounded-keys-v2", rule)
        width = 20 if rule == "archive" else 8
        tt = np.tile(np.arange(20 - width, 20), (1296, 1))
        if rule == "reservoir":
            tt = (
                np.random.default_rng(772818)
                .random((648, 20))
                .argsort(1)[:, :8]
                .repeat(2, 0)
            )
        np.testing.assert_array_equal(t, tt)
        np.testing.assert_array_equal(c, np.ones_like(tt))
        np.testing.assert_array_equal(a, enc[np.arange(1296)[:, None], tt])
    print(
        "ALL_SCALAR_STORES_MATCH",
        {
            "merges": merges,
            "seconds": time.perf_counter() - start,
            "rows": 1296,
            "writes": 25920,
        },
        flush=True,
    )
    # Source identities remain diagnostics; confirm both preceding visits are replaced.
    for h in range(2):
        retained = np.array(
            [[t in d["pos"][b] for t in times[2 * b + h]] for b in range(648)]
        )
        print(
            "paired history",
            h,
            "target visitor retained",
            int(retained.any(1).sum()),
            flush=True,
        )
    # Check predicted assignments when complete, using explicit b,q,h indexing and own posterior.
    pred_dir = archive / "bounded-assigned-v2"
    if not (pred_dir / "complete.json").exists():
        raise FileNotFoundError(pred_dir / "complete.json")
    import joint_prefix as jp

    report = json.loads((pred_dir / "complete.json").read_text())
    assert sha(pred_dir / "assigned.npz") == report["assigned"]
    assert sha(pred_dir / "records.npz") == report["records"]
    qn = np.random.default_rng(19707424).normal(0, 0.001, raw["query"].shape)
    qn[:, :, 0] = 0
    qy = raw["query"] + qn
    a, b, _ = bi.load(archive, "query")
    np.testing.assert_array_equal(a, u["query"])
    np.testing.assert_array_equal(b, qy)
    local = jp.infer(
        u["query"][:, :, :3].reshape(-1, 3, 7),
        qy[:, :, :3].reshape(-1, 3, 7),
        noise=0.002,
        nodes=321,
    ).reshape(648, 11, 2, 7)
    flat_u = np.array(
        [u["query"][b, q, :3] for b in range(648) for q in range(11) for h in range(2)]
    )
    flat_y = np.array(
        [qy[b, q, :3] for b in range(648) for q in range(11) for h in range(2)]
    )
    flat_p = np.array(
        [values[2 * b + h] for b in range(648) for q in range(11) for h in range(2)]
    )
    all_logits = match.log_ratio(nets, flat_u, flat_y, flat_p).reshape(648, 11, 2, 8)
    with (
        np.load(pred_dir / "assigned.npz") as assigned,
        np.load(pred_dir / "records.npz") as records,
    ):
        for h in range(2):
            cand = np.repeat(values[h::2, None], 11, axis=1).reshape(-1, 8, 2, 7)
            logits = all_logits[:, :, h].reshape(-1, 8)
            occupied = np.repeat(counts[h::2, None] > 0, 11, axis=1).reshape(-1, 8)
            log_prior = np.full_like(logits, -np.inf)
            for i in range(len(logits)):
                log_prior[i, occupied[i]] = -np.log(int(occupied[i].sum()))
            ll = np.column_stack((logits + log_prior, np.zeros(len(logits))))
            pr = np.exp(ll - logsumexp(ll, axis=1)[:, None])
            est = np.zeros((len(pr), 2, 7))
            for i in range(len(pr)):
                est[i] = sum(
                    (pr[i, s] * cand[i, s] for s in range(8)),
                    start=pr[i, -1] * local.reshape(-1, 2, 7)[i],
                )
            np.testing.assert_allclose(
                pr.reshape(648, 11, 9),
                records["p_learned"][:, :, h],
                rtol=0,
                atol=3e-15,
            )
            np.testing.assert_allclose(
                est.reshape(648, 11, 2, 7),
                assigned["learned"][:, :, h],
                rtol=0,
                atol=1e-15,
            )
        for name in ("local", "original", "wait", "wait001", "fifo"):
            np.testing.assert_array_equal(
                assigned[name][:, :, 0], assigned[name][:, :, 1]
            )
        np.testing.assert_allclose(assigned["local"][:, :, 0], local, rtol=0, atol=0)
        np.testing.assert_array_equal(records["t_learned"], times)
        print("BOTH_HISTORY_ASSIGNMENTS_MATCH", assigned["learned"].shape, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so all verification checks execute.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        type=Path,
        help="Directory with the original records, fits and scored results.",
    )
    run(parser.parse_args().archive.resolve())
