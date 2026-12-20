"""Read-only verification of the sealed recall experiment and paired behavioral comparisons."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax

METHODS = (
    "original",
    "local",
    "recall",
    "last1",
    "shuffled",
    "known",
    "local12",
    "mix12",
)
BINARY = ("success", "confirmed", "continuous", "late_hit", "off_table")
LOCK = "24be83195dd24ed0419bc514f6fb9dd4be07c055b4309a6351b280e271df22c9"
FIELDS = (
    "success",
    "confirmed",
    "continuous",
    "late_hit",
    "hit",
    "pinch_mm",
    "object_mm",
    "offset_mrad",
    "command_clipped",
    "peak_edit_mrad",
    "misses",
    "off_table",
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path, expected=None):
    if expected is not None:
        assert digest(path) == expected, path
    return json.loads(path.read_text())


def assignment():
    rng = np.random.default_rng(6137205)
    motors = np.empty((54, 8, 2, 7))
    motors[..., 0, :] = rng.uniform(-0.012, 0.012, size=(54, 8, 7))
    motors[..., 1, :] = rng.uniform(-0.4, 0.6, size=(54, 8, 7))
    motors[:, :2, 1] = 0.0
    motors[:, 2:4, 0] = 0.0
    for bank in motors:
        rng.shuffle(bank)
    earlier = np.concatenate([rng.permutation(24) for _ in range(18)])
    order = rng.permutation(9)
    tasks = np.stack([rng.permutation(order) for _ in range(144)]).ravel()
    scenes = np.empty(1296, dtype=int)
    for task in range(9):
        scenes[tasks == task] = (
            44000
            + task * 100
            + np.stack([rng.permutation(6) for _ in range(24)]).ravel()
        )
    assert np.all(np.diff(np.sort(tasks.reshape(432, 3), axis=1), axis=1) > 0)
    return motors.reshape(432, 2, 7), 43000 + earlier // 12 * 100 + earlier % 12, scenes


def inputs(base, src):
    frozen = base / "recall-assigned-v1"
    record = load(frozen / "complete.json", LOCK)
    assert record["primary"] == 2 and record["format"] == "joint-recall-v1"
    cfg = load(base / "recall-cal-v1.json", record["calibration"])
    assert cfg["files"] == record["programs"] and cfg["source"] == record["models"]
    assert cfg["validation"] == digest(
        base / "runs/joint-stream-select-v1/complete.json"
    )
    assert digest(frozen / "predictions.npz") == record["predictions"]
    lock = load(base / "joint-locked-v1/locked.json", record["models"])
    assert digest(base / "fit-joint-cpu/complete.json") == lock["models"]
    z = dict(np.load(frozen / "predictions.npz", allow_pickle=False))
    stream = base / "runs/joint-stream-test-v1"
    manifest = load(stream / "complete.json", record["measurements"])
    for k, h in {**record["programs"], **manifest["programs"]}.items():
        assert digest(src / k) == h, k
    motor, earlier, targets = assignment()
    np.testing.assert_allclose(motor, manifest["draws"], atol=2.0e-18, rtol=0.0)
    motor = np.asarray(manifest["draws"])
    np.testing.assert_array_equal(z["sources"], earlier)
    np.testing.assert_array_equal(z["targets"].ravel(), targets)
    assert len(np.unique(motor.reshape(432, -1), axis=0)) == 432
    assert sorted(np.unique(targets, return_counts=True)[1]) == [24] * 54
    context_ids = np.arange(432).reshape(27, 2, 8)
    ids = np.arange(432).repeat(3)
    candidates = context_ids[ids // 16]
    identical = (motor[candidates] == motor[ids, None, None]).all(axis=(-1, -2))
    assert np.all(identical.sum(axis=(1, 2)) == 1)
    returning = identical.any(axis=2).argmax(axis=1)
    slot = identical.any(axis=1).argmax(axis=1)
    assert np.array_equal(returning, (ids // 8) % 2) and np.array_equal(slot, ids % 8)
    true = np.arange(2)[None, :] == returning[:, None]
    import joint_recall

    flag, stored = joint_recall.labels(2592)
    np.testing.assert_array_equal(flag, true.ravel())
    np.testing.assert_array_equal(stored, slot.repeat(2))
    data = [np.full((n, 2, 13, 7), np.nan) for n in (432, 1296)]
    source = base / "runs/contact-scenes-v1"
    files = {
        r["file"]: r
        for r in load(source / "complete.json")["rows"]
        if r["role"] in ("practice", "test")
    }
    assert len(files) == len(manifest["rows"]) == 78
    queries = {}
    for row in manifest["rows"]:
        name, scene = row["file"], row["scene"]
        expected = files.pop(name)
        assert row["source"] == expected["sha"] == digest(source / name)
        assert (
            row["sha"] == digest(stream / name)
            and row["task"] == expected["task"]
            and scene == expected["scene"]
        )
        query = row["bank"] == "query"
        assert row["bank"] in ("write", "query") and expected["role"] == (
            "test" if query else "practice"
        )
        selected = np.flatnonzero((targets if query else earlier) == scene)
        with np.load(stream / name, allow_pickle=False) as f:
            ij = np.stack(divmod(selected, 3 if query else 1), axis=1)
            np.testing.assert_array_equal(f["ids"], ij)
            assert len(selected) == row["count"] and f["command"].shape == (13, 7)
            assert f["observed"].shape == (len(selected), 13, 7)
            assert np.all(f["observed"][:, 0] == f["observed"][0, 0])
            data[int(query)][selected, 0] = f["command"]
            data[int(query)][selected, 1] = f["observed"]
        if query:
            queries[name] = row
    assert not files and all(np.isfinite(x).all() for x in data)
    rng = np.random.default_rng(935531)
    clean = data[1][:, 1].copy()
    for x in data:
        x[:, 1, 1:] += rng.normal(0.0, 0.001, x[:, 1, 1:].shape)
    return (
        z,
        cfg["config"]["2"],
        record["results"]["2"],
        data,
        candidates,
        true,
        slot,
        targets,
        queries,
        clean,
    )


def gru(nets, q, y):
    import torch

    with torch.inference_mode():
        items = (
            torch.as_tensor(q, dtype=torch.float32),
            torch.as_tensor(y, dtype=torch.float32),
        )
        return torch.cat(
            [
                torch.stack([model(a, b) for model in nets]).mean(0)
                for a, b in zip(*[x.split(512) for x in items], strict=True)
            ]
        ).numpy()


def forecast(q, start, theta):
    b, g = theta[..., 0, :], theta[..., 1, :]
    r = np.exp(-1.0 / (1.5 * (1.0 + g)))
    e = start - q[..., 0, :]
    result = []
    for t in range(1, q.shape[-2]):
        e = r * e + (1.0 - r) * (b - 1.5 * g * (q[..., t, :] - q[..., t - 1, :]))
        result.append(q[..., t, :] + e)
    return np.stack(result, axis=-2)


def verify_memory(base, z, cfg, report, data, candidates, true, slot, clean):
    import torch

    import joint_mixture
    import joint_model
    import joint_prefix
    import recall_rollout

    torch.set_num_threads(1)
    models = joint_model.load(base / "fit-joint-cpu", "gru")
    past = gru(models, data[0][:, 0], data[0][:, 1]).astype(float)
    q, y = (data[1][:, j].copy() for j in (0, 1))
    assert q.shape == y.shape == (1296, 13, 7)
    query, sensor = q[:, :3].copy(), y[:, :3].copy()
    local = joint_prefix.infer(query, sensor)
    _, evidence = joint_prefix.infer(query, sensor, noise=cfg["novel"], return_log=True)
    local2 = local.repeat(2, axis=0)
    bank = past[candidates].reshape(2592, 8, 2, 7)
    modelled = forecast(
        query.repeat(2, 0)[:, None], sensor.repeat(2, 0)[:, None, 0], bank
    )
    residual = (modelled - sensor.repeat(2, 0)[:, None, 1:]) / cfg["memory"]
    ll = -0.5 * np.sum(residual**2, axis=(-2, -1)) - 14 * np.log(
        cfg["memory"] * np.sqrt(2 * np.pi)
    )
    theta = dict(
        original=np.zeros_like(local2),
        local=local2,
        known=np.where(true.reshape(-1, 1, 1), past[np.arange(432).repeat(6)], local2),
    )
    p = {}
    for size in (1, 2, 4, 8):
        logits = np.c_[ll[:, -size:] - np.log(size), evidence.repeat(2)]
        weights = softmax(logits, axis=1)
        p[size] = weights
        combine = lambda items: (
            weights[:, -1, None, None] * local2
            + np.sum(items * weights[:, :-1, None, None], axis=1)
        )
        theta["recall" if size == 8 else "last" + str(size)] = combine(bank[:, -size:])
        if size == 8:
            theta["shuffled"] = combine(bank[:, [7, 0, 1, 2, 3, 4, 5, 6]])
    # Every two-sample estimate was computed before either twelve-sample comparator.
    theta["local12"] = gru(models, q, y).repeat(2, axis=0)
    theta["mix12"] = joint_mixture.infer(q, y).repeat(2, axis=0)
    drift = {}
    for name, x in dict(**theta, probability=p[8]).items():
        drift[name] = float(abs(z[name] - x).max())
        np.testing.assert_allclose(x, z[name], atol=5.0e-11, rtol=1.0e-10)
    for outcome, mask in (("return", true.ravel()), ("novel", ~true.ravel())):
        stats = report[outcome]
        assert stats["n"] == mask.sum() == 1296
        accept = p[8][:, -1] < 0.5
        np.testing.assert_allclose(stats["acceptance"]["value"], accept[mask].mean())
        if outcome == "return":
            hits = accept & (p[8][:, :-1].argmax(axis=1) == slot.repeat(2))
            np.testing.assert_allclose(stats["correct"]["value"], hits[mask].mean())
        for name, target in stats["means"].items():
            prediction = forecast(q, clean[:, 0], theta[name][mask])
            error = abs(prediction[:, 2:] - clean[:, 3:]).mean() * 1000.0
            np.testing.assert_allclose(error, target, atol=1.0e-9, rtol=1.0e-9)
    # Exercise the actual callback using an independent nonzero command ramp.
    for count in (2, 12):
        sample = np.array([[0.006] * 7, [0.1] * 7])
        callback = recall_rollout.after(count, sample)
        start, step = np.zeros(7), np.full(7, 0.02)
        for t in range(1, count + 4):
            result = callback(start, step, start, np.full(7, 0.1))
            np.testing.assert_allclose(
                result, np.zeros(7) if t <= count else np.full(7, -0.003), atol=1.0e-15
            )
    return drift


def trials(base, src, z, queries, targets, true):
    result = load(base / "recall-results-v1.json")
    folder = base / "runs/recall-roll-v1"
    manifest = load(folder / "complete.json", result["simulation"])
    assert result["lock"] == manifest["reference"] == LOCK
    assert result["code"] == digest(src / "recall_scores.py")
    assert result["blocks"] == 27 and result["per_case"] == 1296
    assert (
        result["scenes"] == len(manifest["rows"]) == 54 and manifest["cells"] == 20736
    )
    for k, h in manifest["programs"].items():
        assert digest(src / k) == h
    paths = base / "runs/contact-scenes-v1"
    values = np.full((1296, 2, 8, len(FIELDS)), np.nan)
    tasks = np.empty(1296, dtype="<U64")
    count = 0
    for row in manifest["rows"]:
        file = folder / row["file"]
        source = queries.pop(file.name)
        assert row["sha"] == digest(file) and row["source"] == source["sha"]
        assert row["scene"] == source["scene"] and row["n"] == 24
        with np.load(paths / file.name, allow_pickle=False) as f:
            meta = json.loads(str(f["metadata"]))
            deadline = len(f["original"])
        indices = np.flatnonzero(targets == row["scene"])
        with np.load(file, allow_pickle=False) as f:
            np.testing.assert_array_equal(f["indices"], indices)
            assert tuple(f["methods"]) == METHODS and tuple(f["fields"]) == FIELDS
            assert (
                str(f["task"]) == source["task"] and int(f["scene"]) == source["scene"]
            )
            assert (
                int(f["nominal"][0]) == meta["summary"]["success"]
                and not f["nominal"][5:7].any()
            )
            assert int(f["nominal"][4]) == (meta["summary"]["success_tick"] or -1)
            values[indices] = f["values"]
            tasks[indices] = source["task"]
            hit = f["values"][..., 4]
            assert np.array_equal(hit != -1, f["values"][..., 0].astype(bool))
            assert np.all((hit == -1) | ((hit > 21) & (hit <= deadline))) and np.all(
                hit == np.floor(hit)
            )
            trials = 0
            for i in indices:
                cache = {}
                for b in range(2):
                    for j, name in enumerate(METHODS):
                        wait = 12 if name in ("original", "local12", "mix12") else 2
                        key = (wait, tuple(z[name][i * 2 + b].ravel()))
                        actual = values[i, b, j]
                        if key in cache:
                            np.testing.assert_array_equal(actual, cache[key])
                        cache[key] = actual
                trials += len(cache)
            assert trials == row["trials"] == int(f["trials"])
            count += trials
    assert (
        not queries
        and np.isfinite(values).all()
        and count == manifest["branches"] == result["unique_branches"]
    )
    for name in BINARY:
        assert np.isin(values[..., FIELDS.index(name)], [0.0, 1.0]).all()
    assert (values[..., 2] <= values[..., 1]).all() and (
        values[..., 1] <= values[..., 0]
    ).all()
    assert not (values[..., 0] * values[..., 3]).any()
    matched, novel = values[true], values[~true]
    np.testing.assert_array_equal(matched[:, [0, 1, 6, 7]], novel[:, [0, 1, 6, 7]])
    np.testing.assert_array_equal(novel[:, 1], novel[:, 5])
    return result, matched, novel, tasks


def verify_scores(result, matched, novel, tasks, slot):
    rng = np.random.default_rng(935621)
    indices = rng.integers(0, 27, size=(20000, 27))
    counts = np.array([np.bincount(x, minlength=27) for x in indices], float)
    output = {}
    checked = 0

    def compare(delta, actual=None, binary=False):
        nonlocal checked
        cells = np.bincount(np.arange(1296) // 48, weights=delta) / 48.0
        interval = np.quantile(counts @ cells / 27.0, [0.025, 0.975])
        mean = delta.sum() / 1296.0
        plus, minus = int((delta > 0).sum()), int((delta < 0).sum())
        if actual is not None:
            np.testing.assert_allclose(
                actual["interval"], interval, atol=5.0e-12, rtol=0.0
            )
            np.testing.assert_allclose(actual["value"], mean, atol=5.0e-12, rtol=0.0)
            if binary:
                assert actual["rescues"] == plus and actual["harms"] == minus
                np.testing.assert_allclose(
                    actual["ci95_pp"], interval * 100.0, atol=5.0e-12, rtol=0.0
                )
                np.testing.assert_allclose(
                    actual["delta_pp"], mean * 100.0, atol=5.0e-12, rtol=0.0
                )
            checked += 1
        return dict(
            positive=plus,
            negative=minus,
            delta_pp=float(100 * mean),
            interval_pp=(100 * interval).tolist(),
        )

    for field in (*BINARY, "pinch_mm", "object_mm"):
        j = FIELDS.index(field)
        a, b = matched[:, :, j], novel[:, :, j]
        report = result["scores"].get(field)
        assert (report is None) == (field == "late_hit")
        part = {}
        for group, values in (("return", a), ("novel", b)):
            totals = values.sum(axis=0)
            diffs = {}
            for i, method in enumerate(METHODS):
                cell = report[group][method] if report else None
                if cell:
                    np.testing.assert_allclose(
                        [cell["total"], cell["mean"]],
                        [totals[i], totals[i] / 1296.0],
                        rtol=1.0e-13,
                        atol=1.0e-12,
                    )
                    if field == "success":
                        for task in np.unique(tasks):
                            assert (
                                report[group]["by_task"][task][method]
                                == values[tasks == task, i].sum()
                            )
                        for lag in range(8):
                            assert (
                                report[group]["by_lag"][str(lag)][method]
                                == values[7 - slot == lag, i].sum()
                            )
                diffs[method] = compare(
                    values[:, 2] - values[:, i],
                    cell and cell["recall_minus"],
                    field in BINARY,
                )
            part[group] = dict(totals=totals.astype(int).tolist(), recall_minus=diffs)
        part["return_minus_novel"] = compare(
            a[:, 2] - b[:, 2], report and report["return_minus_novel"], field in BINARY
        )
        for i, method in enumerate(METHODS):
            first, second = a[:, 2] - a[:, i], b[:, 2] - b[:, i]
            stat = compare(
                (first + second) * 0.5,
                report["balanced_minus_local"]
                if report and method == "local"
                else None,
            )
            stat["positive_cells"] = int((first > 0).sum() + (second > 0).sum())
            stat["negative_cells"] = int((first < 0).sum() + (second < 0).sum())
            part["balanced_minus_" + method] = stat
        if field in BINARY:
            output[field] = part
    assert checked == 108
    return output


def run(base):
    assert __debug__, "Run with assertions enabled."
    src = Path(__file__).resolve().parent
    z, cfg, report, data, candidates, true, slot, targets, queries, clean = inputs(
        base, src
    )
    result, matched, novel, tasks = trials(base, src, z, queries, targets, true)
    summary = verify_scores(result, matched, novel, tasks, slot)
    drift = verify_memory(base, z, cfg, report, data, candidates, true, slot, clean)
    return dict(
        source=LOCK,
        scores=digest(base / "recall-results-v1.json"),
        method_order=METHODS,
        unique_branches=result["unique_branches"],
        checked_intervals=108,
        max_abs_differences=drift,
        binary=summary,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so all verification checks execute.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    print(json.dumps(run(p.parse_args().base), indent=2, allow_nan=False))
