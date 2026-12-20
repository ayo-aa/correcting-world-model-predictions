"""Check each held task replay against its original episode and scoring record.

The audit uses only the archived records and the independent Linux replay.
Every step contributes to the trajectory check. Each bowl episode also
supplies its own event trace, including momentary contact interruptions.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import loop_physics
from loop_physics import COLUMNS, SPECIAL, sha
from loop_plan import PRIMARY, trials


def spans(mask):
    """List the inclusive start and end of each contiguous run of true entries."""
    a = np.asarray(mask)
    if a.ndim != 1 or a.dtype != bool:
        raise ValueError("Require a Boolean time series")
    edges = np.diff(np.r_[0, a.astype(int), 0])
    return [[int(i), int(j)-1] for i, j in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True)]


def inspect_events(values, n, hold, hit):
    if (values.shape != (n+1, len(COLUMNS)) or hold < 1 or not np.isfinite(values).all()
            or not np.isin(values[:, 2:6], (0, 1)).all()):
        raise ValueError("Invalid event record")
    xy, low, free, joint = values[:, 2:6].astype(bool).T
    if not np.array_equal(xy & low & free, joint):
        raise ValueError("Goal components disagree")
    # The simulator starts updating the hold counter on the first command.
    active = np.arange(n+1) > 0
    masks = dict(position=xy, low_and_position=xy & low, free_and_position=xy & free,
                 goal=joint, low=low, free=free)
    events = {k: dict(steps=int((a & active).sum()), spans=spans(a & active)) for k, a in masks.items()}
    actual = next((s+hold-1 for s, e in events["goal"]["spans"] if e-s+1 >= hold), -1)
    if actual != hit:
        raise ValueError("The hold counter disagrees with the first success")
    return events


def audit(root, folder="loop-audit", labels=PRIMARY):
    if len(set(labels)) != len(labels) or not labels:
        raise ValueError("Supply each method once")
    with (root/"loop-score/episodes.csv").open() as stream:
        rows = {(int(x["number"]), x["method"]): x for x in csv.DictReader(stream)}
    out = []
    code = sha(loop_physics.__file__)
    for case in trials().values():
        if case.scope != "primary":
            continue
        for label in labels:
            record = rows[case.number, label]
            name = case.file(label)
            digest = sha(root/"loop"/name)
            if digest != record["source_sha"]:
                raise ValueError("Changed original episode")
            file = root/folder/name
            with np.load(file, allow_pickle=False) as f:
                hit = int(record["success_tick"] or -1)
                n = int(record["ticks"])
                check = dict(strict=True, matched=True, error=0., name=case.task, case=case.number,
                             method=label, code=code, hit=hit, ticks=n, columns=COLUMNS, source=digest)
                for k, v in check.items():
                    np.testing.assert_array_equal(f[k], v, err_msg=name+" "+k)
                if int(record["success"]) != int(hit >= 1) or not str(f["job"]).isdigit():
                    raise ValueError("Invalid outcome or job record")
                extra = {}
                if case.task in SPECIAL:
                    extra = inspect_events(f["values"], n, int(f["hold"]), hit)
                elif f["values"].shape != (0, len(COLUMNS)):
                    raise ValueError("Unexpected event data")
                out.append(dict(case=case.number, task=case.task, method=label, ticks=n, hit=hit,
                                hold=int(f["hold"]), source=digest, replay=sha(file), job=str(f["job"]),
                                events=extra))
    return dict(episodes=len(out), ticks=sum(v["ticks"] for v in out), methods=list(labels),
                jobs=sorted(set(v["job"] for v in out)), code=code, validator=sha(__file__), rows=out)


def main(root, folder, labels):
    data = audit(root, folder, labels)
    name = "replay-"+"-".join(labels)+".json"
    dest = root/"loop-score"/name
    rendered = json.dumps(data, indent=1, sort_keys=True, allow_nan=False)+"\n"
    if dest.exists() and dest.read_text() != rendered:
        raise ValueError("A previous replay report differs")
    if not dest.exists():
        dest.write_text(rendered)
    print(data["episodes"], "episodes", data["ticks"], "steps", "jobs", *data["jobs"])
    for row in data["rows"]:
        if row["events"]:
            print(row["case"], row["method"], row["hit"],
                  {k: v["steps"] for k, v in row["events"].items()}, row["events"]["goal"]["spans"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--folder", default="loop-audit")
    parser.add_argument("--labels", nargs="+", default=PRIMARY)
    args = parser.parse_args()
    main(args.root, args.folder, args.labels)
