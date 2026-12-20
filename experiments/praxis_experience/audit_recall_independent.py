"""Read-only reconstruction of the recall stream and its primary calculations."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import logsumexp

import joint_model as jm
import joint_prefix as prefix

HERE = Path(__file__).resolve().parent
SEED = 935530


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(archive, role):
    folder = archive / f"runs/joint-stream-{role}-v1"
    manifest = json.loads((folder / "complete.json").read_text())
    n = 128 if role == "select" else 432
    assert len(manifest["draws"]) == n
    for name, h in manifest["programs"].items():
        assert sha(HERE / name) == h
    src = np.full((n, 2, 13, 7), np.nan)
    qry = np.full((n, 3, 2, 13, 7), np.nan)
    sw = np.zeros(n, int)
    qw = np.zeros((n, 3), int)
    sid = np.zeros(n, int)
    qid = np.zeros((n, 3), int)
    archives = {
        r["file"]: r
        for r in json.loads(
            (archive / "runs/contact-scenes-v1/complete.json").read_text()
        )["rows"]
    }
    for row in manifest["rows"]:
        assert sha(folder / row["file"]) == row["sha"]
        arc = archives[row["file"]]
        assert row["source"] == arc["sha"] and row["scene"] == arc["scene"]
        assert sha(archive / "runs/contact-scenes-v1" / row["file"]) == arc["sha"]
        with np.load(folder / row["file"], allow_pickle=False) as z:
            ids = z["ids"]
            u = z["command"]
            y = z["observed"]
        assert (
            y.shape == (len(ids), 13, 7)
            and u.shape == (13, 7)
            and row["count"] == len(ids)
        )
        for (motor, rep), obs in zip(ids, y, strict=True):
            if row["bank"] == "write":
                assert rep == 0
                src[motor] = np.stack((u, obs))
                sw[motor] += 1
                sid[motor] = row["scene"]
            else:
                qry[motor, rep] = np.stack((u, obs))
                qw[motor, rep] += 1
                qid[motor, rep] = row["scene"]
    np.testing.assert_array_equal(sw, np.ones(n))
    np.testing.assert_array_equal(qw, np.ones((n, 3)))
    assert (
        np.isfinite(src).all()
        and np.isfinite(qry).all()
        and not set(sid) & set(qid.ravel())
    )
    rng = np.random.default_rng(SEED + int(role == "test"))
    source_u = src[:, 0]
    source_y = src[:, 1].copy()
    source_y[:, 1:] += rng.normal(0.0, 0.001, (n, 12, 7))
    flat = qry.reshape(-1, 2, 13, 7)
    u = flat[:, 0]
    raw = flat[:, 1]
    y = raw.copy()
    y[:, 1:] += rng.normal(0.0, 0.001, (n * 3, 12, 7))
    return source_u, source_y, u, y, raw, sid, qid


def memories(theta):
    n = len(theta)
    bank = []
    same_bank = []
    which = []
    for motor in range(n):
        for rep in range(3):
            for b in range(2):
                ids = np.arange(
                    16 * (motor // 16) + 8 * b, 16 * (motor // 16) + 8 * b + 8
                )
                bank.append(theta[ids])
                same_bank.append(motor in ids)
                which.append(motor % 8)
    return np.asarray(bank, dtype=float), np.array(same_bank), np.array(which)


def candidate_log(u, y, theta, noise):
    rho = np.exp(-1 / (1.5 * (1 + theta[:, :, 1])))
    e = (y[:, 0] - u[:, 0])[:, None]
    squared = np.zeros(theta.shape[:2])
    for t in range(1, len(u[0])):
        step = (u[:, t] - u[:, t - 1])[:, None]
        e = rho * e + (1 - rho) * (theta[:, :, 0] - 1.5 * theta[:, :, 1] * step)
        residual = u[:, t, None] + e - y[:, t, None]
        squared += (residual**2).sum(-1)
    k = u.shape[1] - 1
    return -squared / (2 * noise**2) - 7 * k * np.log(noise * np.sqrt(2 * np.pi))


def posterior(old, new):
    log = np.column_stack((old - np.log(2 * old.shape[1]), new - np.log(2)))
    return np.exp(log - logsumexp(log, axis=1, keepdims=True))


def predict(u, initial, theta, start=0):
    rho = np.exp(-1 / (1.5 * (1 + theta[:, 1])))
    e = initial - u[:, start]
    out = []
    for t in range(start + 1, 13):
        e = rho * e + (1 - rho) * (
            theta[:, 0] - 1.5 * theta[:, 1] * (u[:, t] - u[:, t - 1])
        )
        out.append(u[:, t] + e)
    return np.stack(out, axis=1)


def interval(values):
    blocks = values.reshape(-1, 48).mean(1)
    ids = np.random.default_rng(SEED + 91).integers(
        len(blocks), size=(20000, len(blocks))
    )
    return np.quantile(blocks[ids].mean(1), [0.025, 0.975]).tolist()


def run(archive):
    torch.set_num_threads(1)
    cfg = json.loads((archive / "recall-cal-v1.json").read_text())
    for name, h in cfg["files"].items():
        assert sha(HERE / name) == h
    assert (
        sha(archive / "runs/joint-stream-select-v1/complete.json") == cfg["validation"]
    )
    nets = jm.load(archive / "fit-joint-cpu", "gru")
    # Recompute calibration on its own streams before reading scored summaries.
    for role in ("select", "test"):
        su, sy, u, y, raw, sid, qid = read(archive, role)
        theta = jm.infer(nets, su, sy)
        mem, returning, slot = memories(theta)
        up = u.repeat(2, 0)
        yp = y.repeat(2, 0)
        actual = raw.repeat(2, 0)
        if role == "select":
            for k in (1, 2, 4):
                old = {
                    a: candidate_log(up[:, : k + 1], yp[:, : k + 1], mem, 0.001 * a)
                    for a in (1.0, 1.25, 1.5, 2.0, 2.5, 3.0)
                }
                grid = []
                truth = np.where(returning, slot, 8)
                for b in (1.0, 1.25, 1.5, 2.0, 2.5, 3.0):
                    _, new = prefix.infer(
                        u[:, : k + 1], y[:, : k + 1], noise=0.001 * b, return_log=True
                    )
                    for a, log_old in old.items():
                        log = np.column_stack(
                            (log_old - np.log(16), new.repeat(2) - np.log(2))
                        )
                        log -= logsumexp(log, axis=1, keepdims=True)
                        grid.append((-log[np.arange(len(log)), truth].mean(), a, b))
                np.testing.assert_allclose(
                    grid, cfg["config"][str(k)]["grid"], atol=2.0e-11, rtol=0.0
                )
                best = min(grid)
                assert (
                    cfg["config"][str(k)]["memory"] == 0.001 * best[1]
                    and cfg["config"][str(k)]["novel"] == 0.001 * best[2]
                )
            print("CALIBRATION_REPRODUCED", 3, 36)
            continue
        stored = np.load(
            archive / "recall-assigned-v1/predictions.npz", allow_pickle=False
        )
        np.testing.assert_array_equal(stored["targets"], qid)
        np.testing.assert_array_equal(stored["sources"], sid)
        reconstructed = {}
        for k in (1, 2, 4):
            config = cfg["config"][str(k)]
            local = prefix.infer(u[:, : k + 1], y[:, : k + 1]).repeat(2, 0)
            _, new = prefix.infer(
                u[:, : k + 1], y[:, : k + 1], noise=config["novel"], return_log=True
            )
            old = candidate_log(up[:, : k + 1], yp[:, : k + 1], mem, config["memory"])
            probability = posterior(old, new.repeat(2))
            combined = (
                np.sum(probability[:, :8, None, None] * mem, axis=1)
                + probability[:, 8, None, None] * local
            )
            estimates = dict(
                recall=combined,
                local=local,
                shuffled=np.sum(
                    probability[:, :8, None, None] * np.roll(mem, 1, axis=1), axis=1
                )
                + probability[:, 8, None, None] * local,
                known=np.where(
                    returning[:, None, None], mem[np.arange(len(mem)), slot], local
                ),
                original=np.zeros_like(local),
            )
            for width in (1, 2, 4):
                sub = posterior(old[:, -width:], new.repeat(2))
                estimates[f"last{width}"] = (
                    np.sum(sub[:, :width, None, None] * mem[:, -width:], axis=1)
                    + sub[:, -1, None, None] * local
                )
            accept = probability[:, 8] < 0.5
            correct = accept & (probability[:, :8].argmax(1) == slot)
            errors = {
                name: 1000
                * np.abs(predict(up, actual[:, 0], v)[:, k:] - actual[:, k + 1 :]).mean(
                    (1, 2)
                )
                for name, v in estimates.items()
            }
            reconstructed[str(k)] = {}
            for label, mask in [("return", returning), ("novel", ~returning)]:
                out = dict(
                    n=int(mask.sum()),
                    accepted=int(accept[mask].sum()),
                    correct=int(correct[mask].sum()) if label == "return" else None,
                    acceptance=float(accept[mask].mean()),
                    means={name: float(v[mask].mean()) for name, v in errors.items()},
                    acceptance_ci=interval(accept[mask]),
                    local_minus_recall=float(
                        (errors["local"] - errors["recall"])[mask].mean()
                    ),
                    local_minus_recall_ci=interval(
                        (errors["local"] - errors["recall"])[mask]
                    ),
                )
                reconstructed[str(k)][label] = out
                print("RECONSTRUCTED", k, label, json.dumps(out))
            if k == 2:
                for name, value in estimates.items():
                    np.testing.assert_allclose(
                        value, stored[name], atol=3.0e-13, rtol=0.0
                    )
                np.testing.assert_allclose(
                    probability, stored["probability"], atol=3.0e-13, rtol=0.0
                )
                rng = np.random.default_rng(188)
                perm = rng.permutation(8)
                remapped = posterior(
                    candidate_log(up[:, :3], yp[:, :3], mem[:, perm], config["memory"]),
                    new.repeat(2),
                )
                again = (remapped[:, :8, None, None] * mem[:, perm]).sum(1) + remapped[
                    :, 8, None, None
                ] * local
                np.testing.assert_allclose(again, combined, atol=3.0e-13, rtol=0.0)
                for label, mask in [("return", returning), ("novel", ~returning)]:
                    anchored = {
                        name: float(
                            (
                                1000
                                * np.abs(
                                    predict(up, yp[:, k], estimates[name], start=k)
                                    - actual[:, k + 1 :]
                                ).mean((1, 2))
                            )[mask].mean()
                        )
                        for name in ["recall", "local"]
                    }
                    print("CURRENT_MEASUREMENT_ANCHOR", label, anchored)
                print(
                    "SOURCE_QUERY_COMMAND_IDENTICAL",
                    sum(
                        np.array_equal(su[i], u[i * 3 + j])
                        for i in range(len(su))
                        for j in range(3)
                    ),
                )
                print(
                    "TEST_LAYOUT_COUNTS", dict(zip(*np.unique(qid, return_counts=True)))
                )
        report = json.loads((archive / "recall-assigned-v1/complete.json").read_text())
        assert (
            sha(archive / "recall-assigned-v1/predictions.npz") == report["predictions"]
        )
        assert sha(archive / "recall-cal-v1.json") == report["calibration"]
        for k, groups in reconstructed.items():
            for label, x in groups.items():
                old = report["results"][k][label]
                assert x["n"] == old["n"]
                for name, value in x["means"].items():
                    assert abs(value - old["means"][name]) < 1.0e-11
                np.testing.assert_allclose(
                    x["acceptance_ci"],
                    old["acceptance"]["interval"],
                    atol=1.0e-14,
                    rtol=0.0,
                )
                np.testing.assert_allclose(
                    x["local_minus_recall_ci"],
                    old["comparisons"]["local_minus_recall"]["interval"],
                    atol=1.0e-11,
                    rtol=0.0,
                )
        print("ALL_AGGREGATES_AND_SAVED_PRIMARY_PREDICTIONS_REPRODUCED")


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
