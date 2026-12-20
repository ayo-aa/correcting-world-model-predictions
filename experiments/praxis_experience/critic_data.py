"""Pre-action critic inputs and strictly audited continuation labels.

Inputs preserve every assigned scene, including a missing trigger. Labels are
loaded through an explicit group and never through a broad directory search.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from collect_response import sha, SETTINGS_SHA
from contact_panel import LABELS, LEVELS
from contact_tape import first_probe
from critic_rollouts import versions
from response_design import HISTORY, HORIZON as H, MAX_OBJECTS as K
from transition_panel import pad

INPUTS = ("past", "prior_hand", "prior_obj", "size", "mask", "requested")
ROLES = {"fit", "select", "calibrate", "fresh", "test", "practice"}
GROUP_ROLES = {"fit": {"fit", "select"}, "fresh": {"fresh"}, "calibrate": {"calibrate"}}


def _role(z, row, declared):
    candidates = []
    if "role" in z:
        candidates.append(str(z["role"]))
    if "role" in row:
        candidates.append(row["role"])
    prefix = row["file"].split("-", 1)[0]
    if prefix in ROLES:
        candidates.append(prefix)
    if not candidates and len(declared) == 1:
        candidates.append(next(iter(declared)))
    if not candidates or len(set(candidates)) != 1 or candidates[0] not in declared:
        raise ValueError("Panel row has ambiguous or inconsistent source role")
    return candidates[0]


def windows(panel, roles):
    """Return (all scene records, stacked eligible pre-action inputs).

    Each record has index=None when no trigger qualifies. An eligible index
    addresses the first dimension of every array. Source and panel digests bind
    subsequent labels to these exact inputs. No outcome arrays are loaded here.
    """
    panel = Path(panel)
    roles = set(roles)
    if not roles or not roles <= ROLES:
        raise ValueError("Choose explicit supported roles")
    manifest = panel/"complete.json"
    info = json.loads(manifest.read_text())
    declared = set(info.get("roles", ()))
    if not roles <= declared:
        raise ValueError("Requested roles are absent from this panel")
    assert info["settings"] == SETTINGS_SHA
    assert info["program"] == sha(Path(__file__).with_name("contact_panel.py"))
    digest = sha(manifest)
    records, examples = [], []
    seen = set()
    ordered = []
    for row in info["rows"]:
        assert Path(row["file"]).name == row["file"]
        path = panel/row["file"]
        assert sha(path) == row["sha"]
        with np.load(path, allow_pickle=False) as z:
            role = _role(z, row, declared)
            if role not in roles:
                continue
            scene, task = int(z["scene"]), str(z["task"])
        ordered.append((role, task, scene, row))
    for role, task, scene, row in sorted(ordered, key=lambda r: r[:3]):
        assert scene not in seen
        seen.add(scene)
        with np.load(panel/row["file"], allow_pickle=False) as z:
            np.testing.assert_array_equal(z["settings"], LEVELS)
            assert tuple(z["menu"]) == LABELS
            ticks, already = z["tick"], z["already"]
            hand, objects, commands = z["prior_hand"], z["prior_obj"], z["requested"]
            assert len(ticks) == row["ticks"] and len(ticks) == len(already)
            assert np.all(np.diff(ticks) > 0) and np.all(ticks >= 21)
            count = len(z["size"])
            assert 0 < count <= K
            assert hand.shape == (len(ticks), HISTORY+1, 11)
            assert objects.shape == (len(ticks), HISTORY+1, count, 3)
            assert commands.shape == (len(ticks), len(LABELS), H, 13)
            choice = None
            for j, tick in enumerate(ticks):
                if already[j]:
                    break
                for value in (hand[j, -1], objects[j, -1], commands[j, 0]):
                    assert np.isfinite(value).all()
                if first_probe(int(tick), False, hand[j, -1], objects[j, -1], commands[j, 0]):
                    choice = j
                    break
            record = dict(scene=scene, task=task, role=role, source=row["file"],
                          tick=None if choice is None else int(ticks[choice]),
                          index=None if choice is None else len(examples),
                          source_sha=str(z["source"]), panel_sha=row["sha"],
                          panel_manifest_sha=digest, source_manifest_sha=info["paths"])
            for name in ("prompt", "objects"):
                if name in z:
                    record[name] = z[name].tolist()
            records.append(record)
            if choice is None:
                continue
            selected = dict(past=z["past"][choice], prior_hand=hand[choice],
                            prior_obj=pad(objects[choice], -2), size=pad(z["size"], -2),
                            mask=np.arange(K) < count, requested=commands[choice])
            assert selected["past"].shape == (HISTORY, 13)
            assert all(np.isfinite(value).all() for value in selected.values())
            np.testing.assert_array_equal(selected["requested"][:, :, :12],
                np.broadcast_to(selected["requested"][0:1, :, :12], (len(LABELS), H, 12)))
            examples.append(selected)
    if not records:
        raise ValueError("No scene records for the requested roles")
    shapes = dict(past=(HISTORY, 13), prior_hand=(HISTORY+1, 11),
                  prior_obj=(HISTORY+1, K, 3), size=(K, 3), mask=(K,), requested=(len(LABELS), H, 13))
    arrays = {name: np.stack([row[name] for row in examples]) if examples else
              np.empty((0, *shapes[name]), dtype=bool if name == "mask" else np.float32)
              for name in INPUTS}
    return records, arrays


def _entry(meta, arrays, item, record, level, action, protocol):
    assert meta["protocol"] == protocol
    assert (meta["scene"], meta["task"], meta["role"], meta["source"], meta["shift"],
            meta["level"], meta["action"]) == (record["scene"], record["task"], record["role"],
                                             record["source"], record["tick"], level, action)
    assert meta["world"] == level+2 and meta["settings"] == [0, LEVELS[level]]
    hit = meta["summary"]["success_tick"]
    assert bool(meta["summary"]["success"]) == (hit is not None)
    if hit is not None:
        assert record["tick"] < hit <= meta["deadline"]
    steps = len(arrays["physical"])
    assert steps == min(meta["deadline"], hit+15 if hit is not None else meta["deadline"])
    conditions = arrays["conditions"]
    assert conditions.shape == (steps+1,)
    available = hit is not None and hit+15 <= steps
    retained = bool(conditions[hit+15]) if available else None
    continuous = bool(conditions[hit:hit+16].all()) if available else None
    expected = dict(level=level, action=action, hit=hit, retained=retained,
                    steps=steps, contact_checks=meta["contact_checks"], success=hit is not None,
                    continuous_retention=continuous, late_success=bool(hit is not None and not available))
    assert {key: item[key] for key in expected} == expected
    assert meta["retained"] == retained
    return expected, available


def labels(runs, group, records, n=6):
    """Load [eligible scene, six actions, low/high] from all audited shards.

    Missing +15 checks use NaN, with an explicit retention_available mask.
    Test-role records are rejected before any result directory is accessed.
    """
    runs = Path(runs)
    if group not in GROUP_ROLES or n < 1:
        raise ValueError("Unknown label group or invalid shard count")
    if not records or any(r["role"] not in GROUP_ROLES[group] for r in records):
        raise ValueError("Record roles do not belong to the explicit label group")
    assert len({r["scene"] for r in records}) == len(records)
    active = [r for r in records if r["index"] is not None]
    assert [r["index"] for r in active] == list(range(len(active)))
    assert all((r["tick"] is None) == (r["index"] is None) for r in records)
    wanted = {r["scene"]: r for r in records}
    shape = (len(active), len(LABELS), 2)
    out = {name: np.zeros(shape, dtype=bool) for name in ("success", "late_success", "retention_available")}
    out.update({name: np.full(shape, np.nan) for name in ("retained", "continuous_retention")})
    out.update({name: np.full(shape, -1, dtype=np.int64) for name in ("hit", "steps", "contact_checks")})
    seen, assigned_seen = set(), set()
    allocations, common = [], None
    for part in range(n):
        case = runs/f"critic-{group}-{part}-v1"
        audit = runs/f"critic-{group}-{part}-audit-v1"
        raw = json.loads((case/"complete.json").read_text())
        checked = json.loads((audit/"complete.json").read_text())
        plan = json.loads((case/"plan.json").read_text())
        protocol = json.loads(raw["protocol"])
        assert protocol == checked["protocol"] == plan["protocol"]
        assert protocol["format"] == "critic-native-continuation-v1"
        assert protocol["version"] == versions() and protocol["settings"] == SETTINGS_SHA
        assert (protocol["shard"], protocol["shards"]) == (part, n)
        shared = {k: v for k, v in protocol.items() if k != "shard"}
        if common is None:
            common = shared
        assert shared == common
        assert set(protocol["roles"]) <= GROUP_ROLES[group]
        assert protocol["cells"] == [[level, action] for level in (1, 2) for action in range(len(LABELS))]
        assert checked["source"] == sha(case/"complete.json") and checked["rows"] == raw["rows"]
        assert checked["program"] == sha(Path(__file__).with_name("audit_critic_rollouts.py"))
        assert checked["replay_program"] == sha(Path(__file__).with_name("audit_contact_replan.py"))
        assert len(plan["assigned"]) == len(raw["rows"])
        allocations.append(plan["assigned"])
        for allocation, row in zip(plan["assigned"], raw["rows"], strict=True):
            assert (row["scene"], row["task"], row["role"], row["source"]) == (
                allocation["scene"], allocation["task"], allocation["role"], allocation["file"])
            assert row["scene"] not in assigned_seen
            assigned_seen.add(row["scene"])
            assert row["role"] in GROUP_ROLES[group]
            assert len(row["paths"]) == (0 if row["tick"] is None else 2*len(LABELS))
            if row["scene"] not in wanted:
                continue
            record = wanted[row["scene"]]
            assert (row["task"], row["role"], row["source"], row["tick"]) == (
                record["task"], record["role"], record["source"], record["tick"])
            assert allocation["sha"] == record["source_sha"] and allocation["panel_sha"] == record["panel_sha"]
            assert protocol["source"] == record["source_manifest_sha"]
            assert protocol["panel"] == record["panel_manifest_sha"]
            seen.add(record["scene"])
            if record["index"] is None:
                continue
            cells = set()
            for item in row["paths"]:
                level, action = item["level"], item["action"]
                assert (level, action) in {(c, a) for c in (1, 2) for a in range(len(LABELS))}
                assert (level, action) not in cells
                cells.add((level, action))
                assert Path(item["file"]).name == item["file"]
                file = case/item["file"]
                assert sha(file) == item["sha"]
                with np.load(file, allow_pickle=False) as z:
                    meta = json.loads(str(z["metadata"]))
                    values, available = _entry(meta, z, item, record, level, action, raw["protocol"])
                idx = record["index"], action, level-1
                out["retention_available"][idx] = available
                for name in out:
                    if name == "retention_available":
                        continue
                    value = values[name]
                    out[name][idx] = (-1 if name == "hit" else np.nan) if value is None else value
    all_assigned = sorted((r for rows in allocations for r in rows),
                          key=lambda r: (r["role"], r["task"], r["scene"], r["file"]))
    assert len(all_assigned) == common["total_assigned"]
    assert all(rows == all_assigned[part::n] for part, rows in enumerate(allocations))
    assert seen == set(wanted)
    return out
