"""Scene-family assignment, source-only selection, and durable training claims."""
from contextlib import closing
import sqlite3
from .records import require, validate_record

SOURCES = {"L": {"lift"}, "P": {"push"}, "LP": {"lift", "push"}}


def validate_cohort(records, assignments, *, regime, split):
    """Check each allocated attempt against one externally locked family map."""
    require(regime in SOURCES and split in ("train", "validation", "test"), "Invalid regime or split")
    records = list(records)
    seen = set()
    for record in records:
        m = record.metadata
        if split != "test" and m.get("outcome", {}).get("source_training_eligible") is False:
            raise ValueError("Ineligible source attempt invalidates the allocated cohort")
        validate_record(record, require_replay=split != "test")
        require(assignments.get(m["family_id"]) == m["split"] == split, "Scene-family split mismatch")
        require(split == "test" or m["task"] in SOURCES[regime], "Held-out task in source cohort")
        require(m["attempt_id"] not in seen, "Duplicate attempt")
        seen.add(m["attempt_id"])
    return records


def claim_training_batch(path, records, assignments, *, regime, revision):
    """Claim attempts transactionally before an optimizer invocation. A crash burns the claim."""
    records = validate_cohort(records, assignments, regime=regime, split="train")
    require(records, "Empty training allocation")
    require(all(r.metadata["adapter_revision"] == revision for r in records), "Stale adapter revision")
    counts = [sum(r.metadata["task"] == task for r in records) for task in SOURCES[regime]]
    require(len(set(counts)) == 1, "Joint allocation requires equal source counts")
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS consumed (attempt_id TEXT PRIMARY KEY)")
        try:
            db.executemany("INSERT INTO consumed VALUES (?)", [(r.metadata["attempt_id"],) for r in records])
        except sqlite3.IntegrityError as exc:
            raise ValueError("Attempt already consumed") from exc
    return any(r.arrays["executed_visible"].any() for r in records)


def _start_signature(record):
    """Identify the saved reset, observation prefix and sampler inputs for a paired start."""
    import hashlib
    import json

    m, arrays = record.metadata, record.arrays
    fields = ("family_id", "task", "instruction", "target_id", "landmark", "camera_id", "calibration_id",
              "visibility_rule", "base_checkpoint", "scene_revision", "preprocessing_revision",
              "tracker_revision", "forecast_phase", "hz", "sampler_settings", "sampling_seed",
              "image_hw", "native_horizon", "scene_state_format", "sampling_state_format")
    digest = hashlib.sha256(json.dumps([m[k] for k in fields], sort_keys=True, allow_nan=False).encode())
    # Compare pre-call generators even when a failed candidate has no generated operands.
    generators = {"sampling_video_rng", "sampling_action_rng"}
    sampling = generators if generators <= arrays.keys() else m["sampling_state_fields"]
    keys = {"query_xy_px", "world_to_pixel", *m["scene_state_fields"], *sampling}
    keys.update(key for key in arrays if key.startswith("history_"))
    for key in sorted(keys):
        value = arrays[key]
        digest.update(json.dumps([key, value.dtype.str, value.shape]).encode())
        digest.update(value.tobytes())
    return digest.digest()


def select_source_checkpoint(candidates, assignments, *, regime, allocated_start_ids):
    """Rank checkpoints by source losses measured from each checkpoint's own executions."""
    from math import fsum, isfinite

    require(regime in SOURCES and candidates, "Need a known regime and candidate checkpoints")
    starts = list(allocated_start_ids)
    allocated = set(starts)
    require(starts and len(allocated) == len(starts), "Supply unique allocated start IDs")
    ranking, signatures, attempts, revisions = [], {}, set(), set()
    for step, (revision, observations) in candidates.items():
        require(type(step) is int and step >= 0, "Invalid checkpoint step")
        require(revision not in revisions, "Each checkpoint needs its own revision")
        revisions.add(revision)
        by_task = {task: [] for task in SOURCES[regime]}
        seen = set()
        for record, loss in observations:
            validate_cohort((record,), assignments, regime=regime, split="validation")
            m = record.metadata
            start = m["start_id"]
            require(start in allocated and start not in seen, "Unexpected or duplicate validation start")
            seen.add(start)
            require(m["adapter_revision"] == revision, "Validation record has stale adapter revision")
            require(m["attempt_id"] not in attempts, "Reused validation execution")
            attempts.add(m["attempt_id"])
            signature = _start_signature(record)
            require(signatures.setdefault(start, signature) == signature, "Incomparable validation start context")
            require(isfinite(loss) and loss >= 0, "Invalid validation loss")
            require(m["generation_status"] != "failed" or loss == 0, "Failed generation requires zero scene loss")
            by_task[m["task"]].append(float(loss))
        require(seen == allocated, "Every checkpoint requires every allocated validation start")
        require(all(by_task.values()), "Each checkpoint needs every source task")
        means = [fsum(losses) / len(losses) for losses in by_task.values()]
        ranking.append((fsum(means) / len(means), step))
    score, step = min(ranking)
    return step, score
