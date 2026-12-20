"""Compare audited Praxis continuations with recorded commands on the 54 development layouts.

The original archive calls these layouts test. Every comparison uses its first
eligible trigger. A missed trigger contributes zero to gains over assigned
starts. Missing audit records invalidate the comparison.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from glob import glob
import json
from pathlib import Path

import numpy as np

from contact_panel import H, LABELS, LEVELS, SETTINGS_SHA, sha
from contact_replan import CELLS, check, setup, versions
from contact_scenes import filename, plan


REPLAN = ("grip-replan-[01]-v1",)
AUDIT = ("audit-grip-replan-[01]-v1", "grip-replan-audit-[01]-v1",
         "grip-replan-[01]-audit-v1", "grip-replan-[01]-v1-audit",
         "grip-replan-[01]-v1-audit-v1", "grip-audit-[01]-v1")
SHAPE = (2, len(LABELS))
SOURCE = Path(__file__).parent


@dataclass
class Case:
    """Each matrix orders surfaces low then high and columns by the grip menu.

    Hit times count ticks from the intervention. A value of -1 marks a miss.
    The retention matrix uses 1 for a confirmed hold and -1 for a late finish.
    Zero includes initial misses and measured losses of the goal.
    """
    task: str
    scene: int
    tick: int | None
    deadline: int
    remaining: int = 0
    tape: np.ndarray | None = None
    replan: np.ndarray | None = None
    retained: np.ndarray | None = None


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _read(path):
    return json.loads(path.read_text())


def _manifests(runs, patterns):
    if isinstance(patterns, (str, Path)):
        patterns = [patterns]
    paths = set()
    for pattern in patterns:
        p = Path(pattern)
        if not p.is_absolute() and p.parent.resolve() != runs.resolve():
            p = runs / p
        for match in glob(str(p)):
            path = Path(match)
            file = path / "complete.json" if path.is_dir() else path
            if file.is_file() and file.name == "complete.json":
                paths.add(file)
    return sorted(paths)


def _audited_parts(runs, panel_sha, replan, audit):
    cases = _manifests(runs, replan)
    audits = _manifests(runs, audit)
    if len(cases) != 2 or len(audits) != 2:
        raise FileNotFoundError(f"Expected two replan and two audit manifests. "
                                f"Found {len(cases)} replan and {len(audits)} audit manifests in {runs}.")
    proofs = {}
    for file in audits:
        record = _read(file)
        _require(record["program"] == sha(SOURCE / "audit_contact_replan.py"),
                 f"Audit code differs for {file}.")
        _require(record["source"] not in proofs, f"Duplicated audit source in {file}.")
        proofs[record["source"]] = (file, record)
    parts, hashes = {}, {}
    order = [(task, scene) for role, task, scene in plan() if role == "test"]
    for file in cases:
        raw = _read(file)
        digest = sha(file)
        _require(digest in proofs, f"Missing matching audit for {file}.")
        proof_file, proof = proofs[digest]
        protocol = json.loads(raw["protocol"])
        part = protocol["part"]
        _require(part in (0, 1) and part not in parts, f"Invalid replan part in {file}.")
        expected = dict(panel=panel_sha, part=part, version=versions())
        _require(protocol == proof["protocol"] == expected, f"Protocol mismatch in {file}.")
        _require(raw["rows"] == proof["rows"], f"Audited outcomes differ in {file}.")
        pairs = [(r["task"], r["scene"]) for r in raw["rows"]]
        _require(pairs == order[part::2], f"Missing, repeated or misplaced development scene in {file}.")
        parts[part] = (file.parent, raw)
        hashes[str(part)] = dict(replan=digest, audit=sha(proof_file))
    return parts, hashes


def _archives(runs):
    source = runs / "contact-scenes-v1"
    panel = runs / "contact-test-v1"
    tape = runs / "tape-test-v1"
    src, base, replay = [_read(d / "complete.json") for d in (source, panel, tape)]
    hashes = {d.name: sha(d / "complete.json") for d in (source, panel, tape)}
    _require(src["settings"] == base["settings"] == replay["settings"] == SETTINGS_SHA,
             "The simulator settings differ across archives.")
    _require(base["roles"] == ["test"] and not base["training"] and
             base["paths"] == hashes[source.name] and replay["panel"] == hashes[panel.name],
             "The contact panel and recorded continuations use different sources.")
    for name, digest in {**src["code"], "contact_panel.py": base["program"],
                         "contact_branches.py": base["collector"], "contact_tape.py": replay["code"],
                         "CONTACT_HORIZON.md": replay["design"]}.items():
        _require(sha(SOURCE / name) == digest, f"Archive code differs for {name}.")
    files = {filename(r, t, s) for r, t, s in plan() if r == "test"}

    def index(rows):
        table = {row["file"]: row for row in rows}
        _require(len(rows) == len(files) == 54 and set(table) == files,
                 "An archive has missing, duplicated or unexpected development files.")
        return table

    originals = index([r for r in src["rows"] if r["role"] == "test"])
    panels = index(base["rows"])
    tapes = index(replay["rows"])
    return source, panel, originals, panels, tapes, hashes


def _case(folder, protocol, row, parent, trajectory, tick, replay, counts):
    scene, task = row["scene"], row["task"]
    deadline = parent["deadline"]
    _require((task, scene) == (parent["task"], parent["scene"]) == (replay["task"], replay["scene"])
             and tick == row["tick"] == replay["first"], f"First trigger differs for {scene}.")
    if tick is None:
        _require(not row["paths"], f"Unexpected intervention without a trigger for {scene}.")
        return Case(task, scene, tick, deadline)
    matched = [v for v in replay["rows"] if v["tick"] == tick]
    _require(len(matched) == 1, f"Missing or duplicate first window for {scene}.")
    remaining = matched[0]["remaining"]
    tape = np.asarray(matched[0]["hits"])
    _require(H <= remaining == len(trajectory["original"]) - tick <= deadline - tick
             and tape.shape == SHAPE and tape.dtype.kind in "iu"
             and ((tape == -1) | ((tape > 0) & (tape <= remaining))).all(),
             f"Invalid recorded outcomes for {scene}.")
    _require([(v["level"], v["action"]) for v in row["paths"]] == list(CELLS),
             f"Expected 12 distinct ordered grip branches for {scene}.")
    delays = np.full(SHAPE, -1, dtype=int)
    retention = np.zeros(SHAPE, dtype=int)
    for item in row["paths"]:
        level, action = item["level"], item["action"]
        i = level - 1, action
        name = f"{scene}-{level}-{action}.npz"
        hit, retained = item["hit"], item["retained"]
        _require(item["file"] == name and len(item["sha"]) == 64
                 and item["contact_checks"] >= 0, f"Invalid branch metadata for {name}.")
        _require(hit is None or (type(hit) is int and tick < hit <= deadline),
                 f"Invalid success tick for {name}.")
        steps = deadline if hit is None else min(deadline, hit + 15)
        observed = hit is not None and hit + 15 <= deadline
        _require(item["steps"] == steps and steps >= tick + H and
                 (type(retained) is bool if observed else retained is None),
                 f"Invalid stopping time or retention check for {name}.")
        if hit is not None:
            delays[i] = hit - tick
            retention[i] = int(retained) if observed else -1
        if 0 < tape[i] <= H or 0 < delays[i] <= H:
            _require(tape[i] == delays[i], f"First 12 steps disagree for {name}.")
        file = folder / name
        if file.is_file():
            _require(sha(file) == item["sha"], f"Local branch checksum differs for {name}.")
            with np.load(file, allow_pickle=False) as raw:
                meta = json.loads(str(raw["metadata"]))
                arrays = {k: raw[k] for k in raw.files if k != "metadata"}
            actual = check(meta, arrays, parent, trajectory, tick, level, action)
            _require(meta["protocol"] == protocol and dict(**actual, file=name, sha=item["sha"]) == item,
                     f"Local trajectory differs from audited branch {name}.")
            counts["local_branches_checked"] += 1
        else:
            counts.setdefault("manifest_only_files", []).append(name)
        counts["audited_branches"] += 1
        counts["replan_steps"] += steps
        counts["contact_checks"] += item["contact_checks"]
    return Case(task, scene, tick, deadline, remaining, tape, delays, retention)


def load(runs, replan=REPLAN, audit=AUDIT):
    """Verify both audited halves and the common trigger for every assigned start."""
    runs = Path(runs)
    source, panel, original, panels, tapes, hashes = _archives(runs)
    parts, proofs = _audited_parts(runs, hashes[panel.name], replan, audit)
    checks = dict(analysis_sha=sha(Path(__file__)), archives=hashes, parts=proofs, audited_branches=0,
                  local_branches_checked=0, manifest_only_files=[], replan_steps=0, contact_checks=0)
    cases = []
    for folder, data in parts.values():
        for row in data["rows"]:
            name = filename("test", row["task"], row["scene"])
            tape = tapes[name]
            _require(row["source"] == name and tape["source"] == original[name]["sha"] == sha(source / name)
                     and tape["panel"] == panels[name]["sha"] == sha(panel / name),
                     f"Source or panel checksum differs for {name}.")
            parent, trajectory, tick = setup(source, panel, panels[name])
            cases.append(_case(folder, data["protocol"], row, parent, trajectory, tick, tape, checks))
    return sorted(cases, key=lambda v: v.scene), checks


def _paired(before, after, assigned):
    """Count paired improvements and losses on the same scene and surface."""
    rescued = int((~before & after).sum())
    harmed = int((before & ~after).sum())
    change = rescued - harmed
    return dict(eligible=int(after.size), successes=int(after.sum()), baseline=int(before.sum()),
                rate=float(after.mean()) if after.size else None, rescues=rescued, harms=harmed,
                changed_labels=rescued + harmed,
                change=change / after.size if after.size else None, change_all=change / assigned)


def _levels(before, after, assigned):
    return dict(low=_paired(before[:, 0], after[:, 0], assigned),
                high=_paired(before[:, 1], after[:, 1], assigned),
                both=_paired(before, after, 2 * assigned))


def _joint(y):
    choice = y.sum(1).argmax(1)
    return y[np.arange(len(y)), :, choice]


def _ceiling(y, assigned):
    """Select one grip per start or the best grip on each surface separately."""
    native = y[:, :, 0]
    joint = _joint(y)
    aware = y.any(2)
    disjoint = aware.all(1) & ~y.all(1).any(1)
    gap = aware.sum(1) - joint.sum(1)
    _require(np.array_equal(gap, disjoint.astype(int)), "The oracle gain and split count disagree.")
    return dict(
        fixed={name: _levels(native, y[:, :, k], assigned) for k, name in enumerate(LABELS)},
        joint_oracle=_levels(native, joint, assigned),
        condition_oracle=_levels(native, aware, assigned),
        condition_minus_joint=_paired(joint, aware, 2 * assigned),
        neither=int((~aware.any(1)).sum()), one_surface=int((aware.sum(1) == 1).sum()),
        shared_optimal=int(y.all(1).any(1).sum()), disjoint_optimal=int(disjoint.sum()),
        changed_surface_labels=int((y[:, 0] != y[:, 1]).any(1).sum()),
        changed_first_choice=int((y[:, 0].argmax(1) != y[:, 1].argmax(1)).sum()),
        grip_sensitive_starts=int((y != native[:, :, None]).any((1, 2)).sum()),
        native_rescuable_starts=int((~native & aware).any(1).sum()),
        native_joint_improvable_starts=int((joint.sum(1) > native.sum(1)).sum()))


def _compare(tape, replan, assigned):
    """Measure label changes and the result of applying replay choices to new continuations."""
    before = tape.argmax(2)
    after = replan.argmax(2)
    before_joint = tape.sum(1).argmax(1)
    after_joint = replan.sum(1).argmax(1)
    common = replan[np.arange(len(tape)), :, before_joint]
    conditional = np.take_along_axis(replan, before[..., None], 2)[..., 0]
    changed = tape != replan
    return dict(
        fixed={name: _levels(tape[:, :, k], replan[:, :, k], assigned)
               for k, name in enumerate(LABELS)},
        joint_oracle=_levels(_joint(tape), _joint(replan), assigned),
        condition_oracle=_levels(tape.any(2), replan.any(2), assigned),
        changed_outcomes=int(changed.sum()), changed_starts=int(changed.any((1, 2)).sum()),
        changed_success_sets=int(changed.any(2).sum()),
        changed_first_choices=int((before != after).sum()),
        changed_joint_choices=int((before_joint != after_joint).sum()),
        joint_oracle_minus_tape_choice=_levels(common, _joint(replan), assigned),
        condition_oracle_minus_tape_choice=_levels(conditional, replan.any(2), assigned))


def _retention(hit, status):
    def counts(h, s):
        return dict(successes=int(h.sum()), late=int((s == -1).sum()),
                    retained=int((s == 1).sum()), negative_check=int((h & (s == 0)).sum()))

    def summarize(h, s):
        return dict(low=counts(h[:, 0], s[:, 0]), high=counts(h[:, 1], s[:, 1]), both=counts(h, s))

    return dict(all_branches=summarize(hit, status),
                fixed={name: summarize(hit[:, :, k], status[:, :, k]) for k, name in enumerate(LABELS)})


def _group(rows):
    assigned = len(rows)
    live = [r for r in rows if r.tick is not None]

    def stack(key):
        return np.asarray([getattr(r, key) for r in live], dtype=int).reshape(len(live), *SHAPE)

    tape = stack("tape") > 0
    delay = stack("replan")
    hit = delay > 0
    status = stack("retained")
    remaining = np.asarray([r.remaining for r in live])[:, None, None]
    matched = hit & (delay <= remaining)
    return dict(
        assigned=assigned, eligible=len(live), skipped=assigned - len(live),
        shorter_recordings=sum(r.tick + r.remaining < r.deadline for r in live),
        replan_after_recording=int((hit & ~matched).sum()),
        tape=_ceiling(tape, assigned), replan=_ceiling(hit, assigned),
        replan_at_tape_end=_ceiling(matched, assigned),
        replan_minus_tape=_compare(tape, hit, assigned),
        matched_minus_tape=_compare(tape, matched, assigned),
        retention=_retention(hit, status),
        confirmed_15=_ceiling(status == 1, assigned), possible_15=_ceiling(status != 0, assigned))


def _labels(y):
    numbers = y.sum(0)
    joint = numbers.max()
    aware = y.any(1)
    winners = [[name for name, win in zip(LABELS, level, strict=True) if win] for level in y]
    return dict(low=winners[0], high=winners[1],
                joint_grips=[name for name, n in zip(LABELS, numbers, strict=True) if n == joint],
                joint_value=float(joint / 2), condition_value=float(aware.mean()),
                disjoint_optimal=bool(aware.all() and joint == 1),
                native_rescuable=bool((aware & ~y[:, 0]).any()))


def _detail(row):
    info = dict(task=row.task, scene=row.scene, tick=row.tick, deadline=row.deadline)
    if row.tick is None:
        return info
    recorded = row.tape > 0
    hit = row.replan > 0
    matched = hit & (row.replan <= row.remaining)
    return dict(**info, remaining=row.remaining, tape_delay=row.tape.tolist(),
                replan_delay=row.replan.tolist(), retention=row.retained.tolist(),
                tape=_labels(recorded), replan=_labels(hit), replan_at_tape_end=_labels(matched),
                confirmed_15=_labels(row.retained == 1), possible_15=_labels(row.retained != 0),
                changed_labels=[[LABELS[k] for k in np.flatnonzero(v)] for v in recorded != hit])


def summarize(runs, replan=REPLAN, audit=AUDIT):
    """Return aggregate, task and individual results after verifying the archive."""
    rows, verified = load(runs, replan, audit)
    return dict(
        sample="Original 54 development layouts", verified=verified,
        menu=list(LABELS), surfaces=dict(low=LEVELS[1], high=LEVELS[2]),
        notes=[
            "Fixed grips and both oracles use the original grip as the paired baseline.",
            "Continuation comparisons use recorded commands as the paired baseline.",
            "Each start contributes one low and one high outcome to the combined rate.",
            "The change_all field assigns zero gain to a missed trigger.",
            "The first grip in menu order breaks ties. Each scene also lists every successful grip.",
            "The confirmed_15 scenario counts measured holds. The possible_15 scenario adds late finishes.",
            "Delays count ticks after the trigger. A delay of -1 means the branch missed the goal.",
            "Retention codes use 1 for a confirmed hold, -1 for a late finish and 0 for other branches."],
        aggregate=_group(rows),
        by_task={t: _group([r for r in rows if r.task == t]) for t in dict.fromkeys(r.task for r in rows)},
        scenes=[_detail(r) for r in rows])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--replan", nargs="+", default=REPLAN,
                        help="Match the two original replan folders under RUNS.")
    parser.add_argument("--audit", nargs="+", default=AUDIT,
                        help="Match the two CPU audit folders under RUNS.")
    args = parser.parse_args()
    summary = summarize(args.runs, args.replan, args.audit)
    if args.output is None:
        print(json.dumps(summary, allow_nan=False, indent=2))
    else:
        with args.output.open("x") as f:
            json.dump(summary, f, allow_nan=False, indent=2)
            f.write("\n")
