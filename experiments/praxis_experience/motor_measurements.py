"""Export and analyze the completed motor-memory measurements using NumPy.

Analysis reads the two public CSV files and the repository's bounded_stats module.
Export reads completed private archives and emits an explicit numeric whitelist.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from bounded_stats import TASKS, Paired

METHODS = (
    "original",
    "local",
    "learned",
    "scales",
    "local_fixed",
    "learned_fixed",
    "scales_fixed",
    "wait",
    "wait001",
)
ENDPOINTS = ("success", "confirmed", "continuous")
QUERIES = (0, 1, 2, 3, 4, 5, 10)
BLOCKS = 648
LAYOUT_FIELDS = (
    "layout_id",
    "task",
    "scene_seed",
    "reference_success",
    "reference_confirmed",
    "reference_continuous",
    "reference_success_tick",
    "reference_cutoff_tick",
    "task_deadline_tick",
)
OUTCOME_FIELDS = ("block_id", "query_id", "history_id", "layout_id") + tuple(
    f"{method}_{endpoint}" for method in METHODS for endpoint in ENDPOINTS
)
COMPARISONS = (
    ("learned", "replaced"),
    ("learned", "local"),
    ("learned", "scales"),
    ("learned", "wait"),
    ("learned", "wait001"),
    ("learned", "original"),
    ("learned", "learned_fixed"),
    ("local", "local_fixed"),
    ("local", "wait"),
    ("local", "original"),
    ("scales", "scales_fixed"),
    ("learned_fixed", "local_fixed"),
    ("learned_fixed", "replaced_fixed"),
    ("learned_fixed", "scales_fixed"),
    ("learned_fixed", "wait"),
    ("learned_fixed", "wait001"),
    ("scales", "local"),
    ("scales_fixed", "local_fixed"),
    ("wait", "wait001"),
    ("wait", "original"),
    ("learned_fixed", "original"),
    ("scales", "original"),
    ("wait001", "original"),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_csv(path, fields):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        require(
            tuple(reader.fieldnames or ()) == fields,
            f"Unexpected columns in {Path(path).name}",
        )
        rows = list(reader)
    require(
        all(None not in row and None not in row.values() for row in rows),
        "Malformed CSV row",
    )
    return rows


def load(folder):
    """Require the complete public panel before calculating any result."""
    folder = Path(folder)
    layouts = read_csv(folder / "layouts.csv", LAYOUT_FIELDS)
    require(len(layouts) == 108, "Expected 108 recorded layouts")
    converted = []
    for i, row in enumerate(layouts):
        entry = {k: row[k] if k == "task" else int(row[k]) for k in LAYOUT_FIELDS}
        require(
            entry["layout_id"] == i and entry["task"] == TASKS[i // 12],
            "Invalid layout or task order",
        )
        require(
            entry["scene_seed"] >= 0
            and 33 <= entry["reference_cutoff_tick"] <= entry["task_deadline_tick"],
            "Invalid reference clock",
        )
        flags = [entry[f"reference_{k}"] for k in ENDPOINTS]
        require(
            all(v in (0, 1) for v in flags) and flags[2] <= flags[1] <= flags[0],
            "Invalid reference events",
        )
        hit = entry["reference_success_tick"]
        require(
            (hit == -1 and flags[0] == 0)
            or (21 < hit <= entry["reference_cutoff_tick"] and flags[0] == 1),
            "Reference hit disagrees with success",
        )
        converted.append(entry)
    require(len({r["scene_seed"] for r in converted}) == 108, "Repeated scene seed")
    rows = read_csv(folder / "outcomes.csv", OUTCOME_FIELDS)
    require(len(rows) == BLOCKS * len(QUERIES) * 2, "Missing or extra outcome rows")
    values = np.full(
        (BLOCKS, len(QUERIES), 2, len(METHODS), len(ENDPOINTS)), -1, np.int8
    )
    goals = np.full((BLOCKS, len(QUERIES), 2), -1, int)
    seen = np.zeros(goals.shape, bool)
    for row in rows:
        b, q, h, layout = (int(row[k]) for k in OUTCOME_FIELDS[:4])
        require(
            0 <= b < BLOCKS and q in QUERIES and h in (0, 1) and 0 <= layout < 108,
            "Invalid row identity",
        )
        col = QUERIES.index(q)
        require(not seen[b, col, h], "Duplicate block/query/history row")
        parsed = [int(row[k]) for k in OUTCOME_FIELDS[4:]]
        require(all(v in (0, 1) for v in parsed), "Invalid binary outcome")
        v = np.asarray(parsed, np.int8).reshape(len(METHODS), len(ENDPOINTS))
        require(
            (v[:, 2] <= v[:, 1]).all() and (v[:, 1] <= v[:, 0]).all(),
            "Invalid binary or persistence outcome",
        )
        values[b, col, h], goals[b, col, h], seen[b, col, h] = v, layout, True
    require(
        seen.all() and np.array_equal(goals[:, :, 0], goals[:, :, 1]),
        "Incomplete or unmatched histories",
    )
    goals = goals[:, :, 0]
    require(
        np.array_equal(goals[:, :6:2], goals[:, 1:6:2]),
        "The two query directions use different layouts",
    )
    require(
        all(len(set(row[:6] // 12)) == 3 for row in goals),
        "Exact returns require three distinct target tasks",
    )
    for col in range(len(QUERIES)):
        require(
            np.array_equal(np.bincount(goals[:, col], minlength=108), np.full(108, 6)),
            "Unbalanced query layouts",
        )
    for method in ("original", "local", "local_fixed", "wait", "wait001"):
        j = METHODS.index(method)
        require(
            np.array_equal(values[:, :, 0, j], values[:, :, 1, j]),
            "A history-independent controller changed",
        )
    nominal = np.asarray([[r[f"reference_{k}"] for k in ENDPOINTS] for r in converted])
    require(
        np.array_equal(values[:, -1, 0, 0], nominal[goals[:, -1]]),
        "Ordinary control differs from reference",
    )
    return values, goals, converted


def per_task(tally, layout):
    return {
        task: {
            "total": int(tally[layout // 12 == i].sum()),
            "trials": int(tally[layout // 12 == i].size),
            "mean": float(tally[layout // 12 == i].mean()),
        }
        for i, task in enumerate(TASKS)
    }


def analyze(folder, replicates=20000, seed=910621):
    values, goals, layouts = load(folder)
    stats = Paired(goals, replicates=replicates, seed=seed)
    effects = {}
    for field, endpoint in enumerate(ENDPOINTS):
        raw = {
            name: values[:, :, :, j, field].astype(float)
            for j, name in enumerate(METHODS)
        }
        raw["replaced"] = raw["learned"][:, :, ::-1]
        raw["replaced_fixed"] = raw["learned_fixed"][:, :, ::-1]
        directed = {}
        for name, v in raw.items():
            x = np.empty(goals.shape)
            x[:, :6] = v[:, np.arange(6), np.arange(6) % 2]
            x[:, 6] = v[:, 6].mean(1)
            directed[name] = x
        groups = {}
        for group, cols, shared in (
            ("exact", list(range(6)), False),
            ("ordinary", [6], True),
        ):
            pairs = [
                (a, b)
                for a, b in COMPARISONS
                if not (shared and b.startswith("replaced"))
            ]
            delta = np.stack([directed[a] - directed[b] for a, b in pairs], -1)
            summaries = stats.summarize(delta, cols, binary=not shared)
            totals = {}
            for name, v in raw.items():
                if shared and name.startswith("replaced"):
                    continue
                tally = v[:, cols] if shared else directed[name][:, cols]
                lid = (
                    np.broadcast_to(goals[:, cols, None], tally.shape)
                    if shared
                    else goals[:, cols]
                )
                totals[name] = dict(
                    total=int(tally.sum()),
                    trials=tally.size,
                    mean=float(tally.mean()),
                    by_task=per_task(tally, lid),
                )
            comparisons = {}
            for (a, b), row in zip(pairs, summaries, strict=True):
                if shared:
                    d = raw[a][:, cols] - raw[b][:, cols]
                    row.update(
                        wins=int((d > 0).sum()),
                        losses=int((d < 0).sum()),
                        ties=int((d == 0).sum()),
                    )
                require(
                    row["wins"] - row["losses"]
                    == totals[a]["total"] - totals[b]["total"],
                    "Inconsistent paired totals",
                )
                require(
                    row["wins"] + row["losses"] + row["ties"] == totals[a]["trials"],
                    "Inconsistent paired denominator",
                )
                comparisons[f"{a}_minus_{b}"] = row
            groups[group] = dict(
                n=BLOCKS * len(cols),
                both_histories=shared,
                totals=totals,
                comparisons=comparisons,
            )
        effects[endpoint] = groups
    reference = np.asarray([r["reference_success"] for r in layouts])[goals[:, :6]]
    exact = values[..., 0][:, np.arange(6), np.arange(6) % 2]
    feasibility = {}
    for successful in (0, 1):
        sample = exact[reference == successful]
        d = sample[:, METHODS.index("learned")] - sample[:, METHODS.index("original")]
        feasibility[str(successful)] = dict(
            trials=len(sample),
            original=int(sample[:, 0].sum()),
            learned=int(sample[:, METHODS.index("learned")].sum()),
            wins=int((d > 0).sum()),
            losses=int((d < 0).sum()),
        )
    return dict(
        format="praxis-motor-public-v1",
        methods=list(METHODS),
        endpoints=list(ENDPOINTS),
        history_pairs=BLOCKS,
        layouts=len(layouts),
        exact_queries=3888,
        ordinary_queries=648,
        reference=dict(
            successful_layouts=sum(r["reference_success"] for r in layouts),
            shortened_layouts=sum(
                r["reference_cutoff_tick"] < r["task_deadline_tick"] for r in layouts
            ),
            feasibility=feasibility,
        ),
        effects=effects,
    )


def compare_reference(actual, expected):
    """Verify every published endpoint, total, task effect, discordance and interval."""
    checks = 0
    for endpoint in ENDPOINTS:
        for group in ("exact", "ordinary"):
            got, want = (
                actual["effects"][endpoint][group],
                expected["effects"][endpoint][group],
            )
            for method, row in want["totals"].items():
                for key, value in row.items():
                    np.testing.assert_allclose(
                        got["totals"][method][key], value, rtol=0, atol=1e-12
                    )
                    checks += 1
            for name, row in want["comparisons"].items():
                for key, value in row.items():
                    current = got["comparisons"][name][key]
                    if isinstance(value, dict):
                        require(
                            current.keys() == value.keys(), "Reference task keys differ"
                        )
                        names = sorted(value)
                        np.testing.assert_allclose(
                            [current[k] for k in names],
                            [value[k] for k in names],
                            rtol=0,
                            atol=1e-12,
                        )
                    else:
                        np.testing.assert_allclose(current, value, rtol=0, atol=1e-12)
                    checks += 1
    return checks


def export(runs, destination):
    """Read completed NPZ archives and publish only the specified measurements."""
    runs, destination = Path(runs), Path(destination)
    require(not destination.exists(), "Use a fresh export directory")
    source = runs / "critic-scenes-a6-v1"
    native = json.loads((source / "complete.json").read_text())
    sources = {r["scene"]: r for r in native["rows"] if r["role"] == "fresh"}
    require(len(sources) == 108, "Expected 108 completed reference episodes")
    layout_ids = {scene: i for i, scene in enumerate(sorted(sources))}
    layouts, outcomes = {}, []
    for shard in range(4):
        folder = runs / f"bounded-roll-{shard}-v2"
        manifest = json.loads((folder / "complete.json").read_text())
        require(
            manifest["format"] == "bounded-replay-v1"
            and manifest["part"] == shard
            and manifest["shards"] == 4
            and tuple(manifest["methods"]) == METHODS,
            "Unexpected completed shard",
        )
        for record in manifest["rows"]:
            file = record["file"]
            require(
                Path(file).name == file and digest(folder / file) == record["sha"],
                "Invalid completed rollout",
            )
            scene = record["scene"]
            require(
                scene in sources and scene not in layouts,
                "Missing or repeated reference scene",
            )
            src = sources[scene]
            require(
                src["file"] == file
                and src["sha"] == record["source"]
                and digest(source / file) == src["sha"],
                "Reference archive differs from the evaluated source",
            )
            with np.load(source / file, allow_pickle=False) as z:
                meta = json.loads(str(z["metadata"]))
                cutoff = len(z["original"])
            with np.load(folder / file, allow_pickle=False) as z:
                require(
                    int(z["scene"]) == scene
                    and str(z["task"]) == record["task"]
                    and tuple(z["methods"]) == METHODS,
                    "Rollout identity changed",
                )
                require(tuple(z["keys"][:3]) == ENDPOINTS, "Outcome axes changed")
                ids, values, nominal = z["ids"], z["values"][..., :3], z["nominal"][:3]
            require(
                meta["scene"] == scene
                and meta["task"] == src["task"] == record["task"]
                and meta["summary"]["ticks"] == cutoff
                and meta["summary"]["success"] == bool(nominal[0]),
                "Reference identity or completion changed",
            )
            lid = layout_ids[scene]
            layouts[scene] = dict(
                layout_id=lid,
                task=meta["task"],
                scene_seed=scene,
                reference_success=int(nominal[0]),
                reference_confirmed=int(nominal[1]),
                reference_continuous=int(nominal[2]),
                reference_success_tick=meta["summary"]["success_tick"]
                if meta["summary"]["success_tick"] is not None
                else -1,
                reference_cutoff_tick=cutoff,
                task_deadline_tick=meta["deadline"],
            )
            for (block, query), value in zip(ids, values, strict=True):
                if int(query) not in QUERIES:
                    continue
                require(np.isin(value, (0, 1)).all(), "Nonbinary exported outcome")
                for history in (0, 1):
                    outcomes.append(
                        (
                            int(block),
                            int(query),
                            history,
                            lid,
                            *value[history].astype(int).ravel().tolist(),
                        )
                    )
    require(len(layouts) == 108, "Missing reference layouts")
    destination.mkdir(parents=True)
    with (destination / "layouts.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=LAYOUT_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(layouts[scene] for scene in sorted(layouts))
    with (destination / "outcomes.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(OUTCOME_FIELDS)
        writer.writerows(sorted(outcomes))
    load(destination)
    return len(outcomes)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    writer = sub.add_parser(
        "export", help="Regenerate CSV files from a completed private runs directory"
    )
    writer.add_argument("runs", type=Path)
    writer.add_argument("destination", type=Path)
    for name in ("analyze", "verify"):
        command = sub.add_parser(name)
        command.add_argument("measurements", type=Path)
        if name == "analyze":
            command.add_argument("--replicates", type=int, default=20000)
            command.add_argument("--seed", type=int, default=910621)
            command.add_argument(
                "--out", type=Path, help="Write JSON to a new file; default prints JSON"
            )
        else:
            command.add_argument(
                "reference_report",
                type=Path,
                help="Completed private bounded-task-results-v2.json",
            )
    args = parser.parse_args(argv)
    if args.command == "export":
        count = export(args.runs, args.destination)
        print(f"Exported {count} outcome rows and 108 layout rows.")
    else:
        result = analyze(
            args.measurements,
            getattr(args, "replicates", 20000),
            getattr(args, "seed", 910621),
        )
        if args.command == "verify":
            count = compare_reference(
                result, json.loads(args.reference_report.read_text())
            )
            print(
                f"Verified {count} totals, paired statistics, and intervals against the completed private report."
            )
        else:
            text = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
            if args.out:
                with args.out.open("x", encoding="utf-8") as stream:
                    stream.write(text)
            else:
                print(text, end="")


if __name__ == "__main__":
    main()
