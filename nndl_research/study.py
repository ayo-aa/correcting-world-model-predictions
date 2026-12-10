"""Schedule the primary nine trajectory fits and their paired transfer evaluations."""
from contextlib import contextmanager
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import time
from tempfile import NamedTemporaryFile
import uuid

from .correction import load_adapter
from .data import SOURCES
from .experiment import InsufficientValidationSupport, _json, _read, check_plan, run_experiment


REGIMES = ("L", "P", "LP")
SEEDS = (0, 1, 2)
TASKS = ("lift", "push", "drawer")


class QualificationPending(Exception):
    """An external source measurement or protocol decision still needs evidence."""


class RegimeQualificationPending(QualificationPending):
    """The same source audit blocks every training seed in the regime on this worker."""


class RegimeMachineCheckFailed(RegimeQualificationPending):
    """A measured machine check failed for all fits using this regime and execution profile."""


class SharedSourceAuditBusy(RegimeQualificationPending):
    """Another worker owns the machine audit needed by otherwise available fits."""


class StudyPause(Exception):
    """The allocation needs to release its claim at the next durable boundary."""


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _study_implementation():
    package = Path(__file__).parent
    files = sorted(package.rglob("*.py")) + [package / "tracker_spec.json"]
    return {str(path.relative_to(package)): _file_hash(path) for path in files}


def _start(task, scene_seed):
    scheme = "legacy" if task == "drawer" else "source-v1"
    family = f"{task}-{scheme}-{scene_seed}"
    return dict(task=task, family_id=family, start_id=family, scene_seed=scene_seed,
                sampling_seed=scene_seed)


def _check_allocations(config):
    mode = config.get("study_mode", "independently_reviewed")
    if mode not in ("autonomous_initial", "independently_reviewed"):
        raise ValueError("Unknown study mode")
    if mode == "autonomous_initial" and config["protocol_status"] != "locked":
        raise ValueError("Freeze the autonomous protocol before collecting any source or target data")
    p = config["protocol"]
    for key in ("train_attempts", "batch_size", "validation_per_task", "test_per_task", "width"):
        if type(p[key]) is not int or p[key] <= 0:
            raise ValueError(f"Declare a positive integer for {key}")
    for key in ("train_seed_start", "validation_seed_start", "test_seed_start", "bootstrap_seed"):
        if type(p[key]) is not int or p[key] < 0:
            raise ValueError(f"Declare a nonnegative integer for {key}")
    size, batch = p["train_attempts"], p["batch_size"]
    if size % batch or batch % 2:
        raise ValueError("Training needs complete batches and equal joint source counts")
    if p["validate_after"] != sorted(set(p["validate_after"])) or not p["validate_after"] or any(
        type(i) is not int or not 0 <= i <= size // batch for i in p["validate_after"]
    ):
        raise ValueError("Declare ascending unique validation checkpoints within the training schedule")
    intervals = sorted((p[k], p[k] + length) for k, length in (
        ("train_seed_start", size), ("validation_seed_start", p["validation_per_task"]),
        ("test_seed_start", p["test_per_task"])))
    if any(a[1] > b[0] for a, b in zip(intervals, intervals[1:])):
        raise ValueError("Training, validation and test scene-family ranges overlap")
    if config["protocol_status"] not in ("source_development", "locked"):
        raise ValueError("Declare protocol_status as source_development or locked")


def target_starts(config):
    p = config["protocol"]
    return [_start(task, p["test_seed_start"] + index)
            for task in TASKS for index in range(p["test_per_task"])]


def source_plan(config, regime, seed):
    """Return the shared family assignment and matched source schedule for one fit."""
    _check_allocations(config)
    if regime not in REGIMES or seed not in SEEDS:
        raise ValueError("Choose a declared study regime and initialization seed")
    p = config["protocol"]
    tasks = sorted(SOURCES[regime])
    starts = [_start(task, p["train_seed_start"] + index)
              for index in range(p["train_attempts"] // len(tasks)) for task in tasks]
    batches = [starts[i:i + p["batch_size"]] for i in range(0, len(starts), p["batch_size"])]
    validation = [_start(task, p["validation_seed_start"] + i)
                  for task in tasks for i in range(p["validation_per_task"])]
    families = {}
    for task in ("lift", "push"):
        for key, count, split in (("train_seed_start", p["train_attempts"], "train"),
                                  ("validation_seed_start", p["validation_per_task"], "validation")):
            for i in range(count):
                families[_start(task, p[key] + i)["family_id"]] = split
    families.update({s["family_id"]: "test" for s in target_starts(config)})
    return dict(regime=regime, training_seed=seed, width=p["width"], optimizer=p["optimizer"],
                study_mode=config.get("study_mode", "independently_reviewed"),
                interrupted_attempts="replace_and_disclose", validation_support="frozen_visible_timestamps",
                batches=batches, validation=validation, validate_after=p["validate_after"],
                families=families, train_attempts=len(starts), validation_starts=len(validation))


@contextmanager
def _claim(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in (errno.EACCES, errno.EAGAIN):
                raise
            yield False
        else:
            try:
                yield True
            finally:
                fcntl.flock(stream, fcntl.LOCK_UN)


def _publish_once(path, value):
    """Compare and publish immutable metadata while workers race to freeze a stage."""
    try:
        _json(path, value)
    except FileExistsError:
        pass
    if _read(path) != value:
        raise ValueError(f"Published study metadata differs from the requested run at {path}")


def _event(unit, stage, status, **values):
    log = unit / "activity"
    log.mkdir(exist_ok=True)
    row = dict(stage=stage, status=status, time=time.time(), host=socket.gethostname(),
               job_id=os.environ.get("SLURM_JOB_ID"), **values)
    _json(log / f"{time.time_ns()}-{uuid.uuid4().hex}.json", row)
    print(json.dumps(dict(unit=unit.name, **row)), flush=True)


def _check_schedule(prepared, declared):
    check_plan(prepared)
    for key, value in declared.items():
        if key in ("validation", "batches"):
            left = [prepared[key]] if key == "validation" else prepared[key]
            right = [value] if key == "validation" else value
            if len(left) != len(right) or any(len(a) != len(b) for a, b in zip(left, right)):
                raise ValueError("Prepared source schedule changed size")
            for actual, expected in zip(left, right):
                if any(any(s.get(k) != v for k, v in t.items()) for s, t in zip(actual, expected)):
                    raise ValueError("Prepared source starts differ from the locked allocation")
        elif prepared.get(key) != value:
            raise ValueError(f"Prepared source plan changed {key}")


def _source(config, regime, seed, unit, native, pause):
    plan, backend = native.prepare_source(config, regime, seed, unit, pause)
    _check_schedule(plan, source_plan(config, regime, seed))
    if config["protocol_status"] != "locked":
        raise QualificationPending("Source qualification is ready. Lock the source protocol before fitting.")
    pause()
    try:
        selection = run_experiment(plan, unit / "source", backend, pause=pause)
    except InsufficientValidationSupport as exc:
        if config.get("study_mode") == "autonomous_initial":
            raise RuntimeError(f"Source validation failed its frozen visibility requirement. {exc}") from None
        raise QualificationPending(str(exc)) from None
    marker = _selection(unit)
    if marker["adapter_identity"] != selection["adapter_identity"]:
        raise ValueError("Selected checkpoint differs from the source result")
    _publish_once(unit / "selected.json", marker)


def _selection(unit):
    source = unit / "source"
    selection = _read(source / "selection.json")
    path = source / selection["checkpoint"]
    plan = _read(source / "plan.json")["plan"]
    _, metadata, identity = load_adapter(path, backbone_id=plan["backbone_id"], regime=plan["regime"])
    if identity != selection["adapter_identity"]:
        raise ValueError("Selected adapter weights differ from the source selection")
    return dict(**selection, revision=metadata["revision"], checkpoint_sha256=_file_hash(path),
                plan_sha256=_file_hash(source / "plan.json"), selection_sha256=_file_hash(source / "selection.json"),
                validation_curve_sha256=_file_hash(source / "source-validation.json"))


def _evaluation(config, seed, unit, selected, native, evaluator, pause, on_progress=None):
    if _selection(unit) != selected:
        raise ValueError("The source selection changed after the test protocol was frozen")
    inputs_path = unit / "evaluation-inputs.json"
    if (unit / "evaluation" / "capture-complete.json").exists() or (unit / "captures-complete.json").exists():
        inputs = _read(inputs_path)
        starts, capture = inputs["starts"], None
        readout = inputs["readout"]
        if readout is not None and not (Path(readout) / "manifest.json").is_file():
            readout = None
    else:
        plan = _read(unit / "source" / "plan.json")["plan"]
        selection = dict(selected, checkpoint_path=str((unit / "source" / selected["checkpoint"]).resolve()))
        starts, capture, readout = native.prepare_evaluation(config, plan, selection, unit, pause)
        allocated = target_starts(config)
        if len(starts) != len(allocated) or any(any(a.get(k) != v for k, v in b.items())
                                               for a, b in zip(starts, allocated)):
            raise ValueError("Target starts differ from the frozen evaluation schedule")
        intended_readout = config["native_backend"].get("evaluation_readout", unit.parent / "independent-readout")
        readout_path = str(readout or intended_readout) if readout or intended_readout else None
        _publish_once(inputs_path, dict(starts=starts, readout=readout_path))
        if readout is not None and not (Path(readout) / "manifest.json").is_file():
            readout = None
    auto = config.get("study_mode") == "autonomous_initial"
    options = dict(study_mode="autonomous_initial", on_progress=on_progress) if auto else {}
    report = evaluator(unit / "evaluation", starts, model_id=selected["adapter_identity"],
                       training_seed=seed, capture=capture, readout=None if auto else readout,
                       bootstrap_seed=config["protocol"]["bootstrap_seed"],
                       motion_cutpoints_cm=config["protocol"].get("motion_cutpoints_cm", ()), pause=pause, **options)
    if report["capture_complete"]:
        _publish_once(unit / "captures-complete.json", dict(allocated_starts=len(starts),
                      model_id=selected["adapter_identity"], inputs_sha256=_file_hash(inputs_path)))
    else:
        raise QualificationPending("The designated test pairs still require collection or recovery.")
    if auto:
        physical = _read(unit / "evaluation" / "physical-results.json")
        if not physical["capture_complete"] or physical["model_id"] != selected["adapter_identity"]:
            raise ValueError("The machine outcome report differs from the selected checkpoint or capture receipts")
        _publish_once(unit / "evaluated.json", dict(study_mode="autonomous_initial",
                      model_id=selected["adapter_identity"], training_seed=seed, report_sha256=_digest(physical),
                      allocated_starts=len(starts), physical_results_complete=physical["physical_results_complete"]))
        return
    if report["forecast_readout_pending"]:
        raise QualificationPending("Held-out pairs are saved. Independent forecast annotations are pending.")
    supported = any(arm["executed_visible"] > 0 for row in report["starts"]
                    for arm in (row.get("arms") or {}).values())
    if supported and report["readout_qualification"]["status"] != "externally_accepted":
        review = report["readout_qualification"]["status"]
        raise QualificationPending(f"Independent forecast readout review has status {review}. See evaluation/evaluation.json.")

    _publish_once(unit / "evaluated.json", dict(model_id=selected["adapter_identity"],
                  training_seed=seed, report_sha256=_digest(report), allocated_starts=len(starts)))


def _claim_available(stage, units, action, pause):
    done = "selected.json" if stage == "source" else "evaluated.json"
    pending, busy, regime_holds, failed, retryable = {}, [], {}, {}, []
    for regime, seed, unit in units:
        pause()
        if (unit / done).exists():
            continue
        if regime in regime_holds:
            detail, machine_failed, shared_busy = regime_holds[regime]
            pending[unit.name] = detail
            if shared_busy:
                retryable.append(unit.name)
            if machine_failed:
                failed[unit.name] = detail
            continue
        with _claim(unit / "claim.lock") as acquired:
            if not acquired:
                busy.append(unit.name)
                continue
            if (unit / done).exists():
                continue
            _event(unit, stage, "started")
            try:
                action(regime, seed, unit)
            except QualificationPending as exc:
                pending[unit.name] = str(exc)
                if isinstance(exc, RegimeQualificationPending):
                    regime_holds[regime] = (str(exc), isinstance(exc, RegimeMachineCheckFailed),
                                           isinstance(exc, SharedSourceAuditBusy))
                if isinstance(exc, SharedSourceAuditBusy):
                    retryable.append(unit.name)
                if isinstance(exc, RegimeMachineCheckFailed):
                    failed[unit.name] = str(exc)
                _event(unit, stage, "machine_check_failed" if unit.name in failed else "deferred", detail=str(exc))
            except StudyPause as exc:
                _event(unit, stage, "paused", detail=str(exc))
                raise
            except (OSError, ValueError, RuntimeError) as exc:
                if stage != "autonomous":
                    raise
                detail = f"{type(exc).__name__}: {exc}"
                failed[unit.name] = pending[unit.name] = detail
                _event(unit, stage, "execution_failed", detail=detail)
            else:
                _event(unit, stage, "completed")
    return dict(stage=stage, pending=pending, machine_failures=failed, active_elsewhere=busy, shared_audits=retryable)


def _work(stage, units, action, pause, wait_for_peer):
    remaining = units
    pending, failed = {}, {}
    while True:
        progress = _claim_available(stage, remaining, action, pause)
        for _, _, unit in remaining:
            pending.pop(unit.name, None)
        pending.update(progress["pending"])
        failed.update(progress["machine_failures"])
        busy = set(progress["active_elsewhere"])
        shared = set(progress["shared_audits"])
        # In the initial study, a claimed fit already has its own worker through
        # evaluation. A shared audit can unlock unclaimed fits for this worker.
        retry = shared if stage == "autonomous" else busy
        if not retry or wait_for_peer is None:
            return dict(stage=stage, pending=pending, machine_failures=failed,
                        shared_audits=sorted(shared), active_elsewhere=sorted(busy))
        # Each scan first consumes every independent unit. Revisit only the units
        # another worker held, including those it released at its deadline.
        remaining = [(regime, seed, unit) for regime, seed, unit in remaining if unit.name in (retry | busy)]
        pause()
        wait_for_peer()
        pause()


def _replace_json(path, value):
    """Publish a complete progress snapshot on the same filesystem."""
    with NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(tmp, path)
            fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            tmp.unlink(missing_ok=True)


def _outcome_counts(designated):
    cells = ("both_success", "both_failure", "rescue", "regression")
    return dict(designated_starts=designated, complete_pairs=0, infrastructure_missing=0,
                paired_outcomes=dict.fromkeys(cells, 0))


def _summarize_counts(total):
    n = total["complete_pairs"]
    designated = total["designated_starts"]
    cells = total["paired_outcomes"]
    total["pending_pairs"] = designated - n - total["infrastructure_missing"]
    if sum(cells.values()) != n or total["pending_pairs"] < 0:
        raise ValueError("Machine outcome cells disagree with the designated pair counts")
    total["observed_frozen_success_rate"] = (cells["both_success"] + cells["regression"]) / n if n else None
    total["observed_adapted_success_rate"] = (cells["both_success"] + cells["rescue"]) / n if n else None
    total["observed_delta_pp"] = 100 * (cells["rescue"] - cells["regression"]) / n if n else None
    total["full_delta_pp"] = total["observed_delta_pp"] if n == designated else None


def _fit_coverage(unit):
    file = unit / "evaluation" / "progress.json"
    cache = unit / "machine-coverage.json"
    if not file.is_file():
        return {"tasks": {}}
    with file.open() as stream:
        stat = os.fstat(stream.fileno())
        stamp = [stat.st_ino, stat.st_mtime_ns, stat.st_size]
        if cache.is_file():
            current = _read(cache)
            if current.get("progress_version") == stamp:
                return current
        report = json.load(stream)
    selection = _read(unit / "selected.json")
    if selection["adapter_identity"] != report["model_id"]:
        raise ValueError("Machine outcome progress differs from its selected model")
    metrics = ("designated_starts", "complete_pairs", "infrastructure_missing", "pending_pairs",
               "paired_outcomes", "delta_pp", "observed_success_delta_pp", "paired_tracking_proxy_delta_px")
    fit = dict(model_id=report["model_id"], training_seed=report["training_seed"], progress_version=stamp,
               tasks={k: {m: row[m] for m in metrics if m in row} for k, row in report["tasks"].items()})
    _replace_json(cache, fit)
    return fit


def _machine_progress(root, units, per_task):
    """Aggregate physical receipts while preserving missing data and training regime."""
    with (root / "progress.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        fits = {}
        totals = {task: _outcome_counts(per_task * len(units)) for task in TASKS}
        by_regime = {r: {task: _outcome_counts(per_task * len(SEEDS)) for task in TASKS} for r in REGIMES}
        for regime, _, unit in units:
            fit = _fit_coverage(unit)
            pubs = unit / "source" / "publications"
            batches = [int(p.name) for p in pubs.glob("[0-9]*") if p.name.isdecimal() and (p / "state.json").is_file()]
            events = sorted((unit / "activity").glob("*.json"))
            fits[unit.name] = dict(fit, published_source_batches=max(batches, default=0),
                                  checkpoint_selected=(unit / "selected.json").is_file(),
                                  published=(unit / "evaluated.json").is_file(),
                                  latest_event=_read(events[-1]) if events else None)
            for task, report in fit["tasks"].items():
                for counts in (totals[task], by_regime[regime][task]):
                    counts["complete_pairs"] += report["complete_pairs"]
                    counts["infrastructure_missing"] += report["infrastructure_missing"]
                    for cell in counts["paired_outcomes"]:
                        counts["paired_outcomes"][cell] += report["paired_outcomes"][cell]
        for group in [totals, *by_regime.values()]:
            for counts in group.values():
                _summarize_counts(counts)
        summary = dict(study_mode="autonomous_initial", scope="Initial primary trajectory study",
                       designated_fits=len(units), published_fits=sum(f["published"] for f in fits.values()),
                       unit_of_count="Paired executions per fit and designated scene. Each fit reuses the scene registry.",
                       pooled_scope="The tasks table describes pooled coverage and success across regimes and training seeds.",
                       forecast_measure="Frozen tracker proxy. Independent forecast accuracy awaits review.",
                       tasks=totals, by_regime=by_regime, fits=fits)
        _replace_json(root / "progress.json", summary)
        return summary


def _autonomous_study(config, root, units, native, evaluator, pause, wait_for_peer):
    from .evaluation import summarize_training_seeds
    starts = target_starts(config)
    plans = {unit.name: source_plan(config, regime, seed) for regime, seed, unit in units}
    study_lock = dict(study_mode="autonomous_initial", protocol_sha256=_file_hash(root / "study.json"),
                      implementation_sha256=_file_hash(root / "implementation.json"), test_starts=starts,
                      families=next(iter(plans.values()))["families"],
                      source_plan_sha256={name: _digest(plan) for name, plan in plans.items()})
    _publish_once(root / "protocol-lock.json", study_lock)
    lock_id = _digest(study_lock)
    n = config["protocol"]["test_per_task"]

    def fit(regime, seed, unit):
        if not (unit / "selected.json").is_file():
            _source(config, regime, seed, unit, native, pause)
        selected = _read(unit / "selected.json")
        _publish_once(unit / "test-lock.json", dict(protocol_lock_sha256=lock_id, selection=selected))
        pause()

        def progress(report):
            if report["model_id"] != selected["adapter_identity"] or report["training_seed"] != seed:
                raise ValueError("Machine outcome progress differs from its selected model")
            _machine_progress(root, units, n)

        _evaluation(config, seed, unit, selected, native, evaluator, pause, on_progress=progress)
        progress(_read(unit / "evaluation" / "physical-results.json"))

    _machine_progress(root, units, n)
    try:
        schedule = _work("autonomous", units, fit, pause, wait_for_peer)
    finally:
        coverage = _machine_progress(root, units, n)
    if coverage["published_fits"] < len(units):
        return dict(schedule, stage="partial", published_fits=coverage["published_fits"],
                    designated_fits=len(units), progress_file=str(root / "progress.json"))
    reports, evaluations = {}, {}
    for regime, _, unit in units:
        report = _read(unit / "evaluation" / "physical-results.json")
        marker = _read(unit / "evaluated.json")
        if _digest(report) != marker["report_sha256"] or _selection(unit) != _read(unit / "selected.json"):
            raise ValueError(f"Published machine report or source checkpoint differs at {unit}")
        reports.setdefault(regime, []).append(report)
        evaluations[unit.name] = marker
    complete = all(m["physical_results_complete"] for m in evaluations.values())
    result = dict(stage="complete" if complete else "terminal_partial", study_mode="autonomous_initial",
                  physical_results_complete=complete, scope="Initial primary trajectory study",
                  independent_forecast_accuracy="separate independent readout and review",
                  protocol_lock_sha256=lock_id, evaluations=evaluations,
                  across_training_seeds={k: summarize_training_seeds(v, context_policy="stratify")
                                         for k, v in reports.items()})
    _publish_once(root / ("complete.json" if complete else "terminal-partial.json"), result)
    return result


def run_study(config, root, *, native=None, evaluator=None, pause=lambda: None, wait_for_peer=None):
    """Claim available fits, freeze all selections, and claim available test evaluations."""
    _check_allocations(config)
    if native is None:
        from . import study_native as native
    if evaluator is None:
        from .evaluation import run_paired_evaluation as evaluator
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    declared = {k: v for k, v in config.items() if k != "protocol_status"}
    if config["protocol_status"] == "locked":
        _publish_once(root / "implementation.json", _study_implementation())
        _publish_once(root / "study.json", declared)
    else:
        drafts = root / "source-development"
        drafts.mkdir(exist_ok=True)
        _publish_once(drafts / f"{_digest(declared)}.json", declared)
    units = [(regime, seed, root / f"{regime}-seed-{seed}") for seed in SEEDS for regime in REGIMES]
    if config.get("study_mode") == "autonomous_initial":
        return _autonomous_study(config, root, units, native, evaluator, pause, wait_for_peer)
    source = _work("source", units, lambda regime, seed, unit: _source(
        config, regime, seed, unit, native, pause), pause, wait_for_peer)
    if any(not (u / "selected.json").is_file() for _, _, u in units):
        return source
    if config["protocol_status"] != "locked":
        return dict(stage="source", pending={"protocol": "Lock the protocol before target evaluation."},
                    active_elsewhere=[])
    locked = {u.name: _read(u / "selected.json") for _, _, u in units}
    for _, _, unit in units:
        if _selection(unit) != locked[unit.name]:
            raise ValueError("The selected source checkpoint differs from its publication")
    freeze = dict(protocol_sha256=_digest(declared), implementation_sha256=_file_hash(root / "implementation.json"),
                  selections=locked, test_starts=target_starts(config))
    _publish_once(root / "test-lock.json", freeze)
    evaluation = _work("evaluation", units, lambda regime, seed, unit: _evaluation(
        config, seed, unit, locked[unit.name], native, evaluator, pause), pause, wait_for_peer)
    if any(not (u / "evaluated.json").is_file() for _, _, u in units):
        return evaluation
    from .evaluation import summarize_training_seeds
    reports = {}
    for regime, _, unit in units:
        path = unit / "evaluation" / "evaluation.json"
        report = _read(path)
        if _digest(report) != _read(unit / "evaluated.json")["report_sha256"]:
            raise ValueError(f"Evaluation report changed after publication at {path}")
        reports.setdefault(regime, []).append(report)
    readout_protocols = {report["readout_protocol_sha256"] for group in reports.values() for report in group
                         if report.get("readout_protocol_sha256") is not None}
    if len(readout_protocols) > 1:
        raise ValueError("The independent readout protocol differs across selected models")
    summary = {regime: summarize_training_seeds(group) for regime, group in reports.items()}
    result = dict(stage="complete", scope="Primary trajectory adapters and paired frozen reference",
                  across_training_seeds=summary,
                  test_lock_sha256=_digest(freeze), evaluations={u.name: _read(u / "evaluated.json")
                                                               for _, _, u in units})
    _publish_once(root / "complete.json", result)
    return result
