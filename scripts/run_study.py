"""Run all available primary study work within the current GPU allocation."""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nndl_research.study import StudyPause, run_study


def evidence_state(config, root, *, include_work=True):
    """Watch only external review files and work receipts while the allocation is idle."""
    native = config["native_backend"]
    files = set()
    for name in ("evidence_dir", "evaluation_readout"):
        directory = Path(native[name])
        files.update(directory.rglob("*.json"))
    files.update(Path(spec["path"]) for spec in native.get("evidence", {}).values())
    if include_work:
        for pattern in ("*/selected.json", "*/evaluated.json", "*/evaluation/capture-complete.json",
                        "source-qualification/*/allocation.json"):
            files.update(root.glob(pattern))
    entries = []
    for path in sorted(files):
        try:
            info = path.stat()
        except FileNotFoundError:
            continue
        entries.append((str(path), info.st_ino, info.st_size, info.st_mtime_ns))
    return entries


def run_allocation(config, root, pause, *, wait_for_evidence, sleep=time.sleep, worker=run_study):
    if config.get("study_mode") == "autonomous_initial":
        if wait_for_evidence:
            raise ValueError("Autonomous initial runs finish available machine work within the allocation")
        # A peer owns its selected fit through evaluation. Idle workers release
        # their allocation once all remaining fits are claimed or incompatible.
        result = worker(config, root, pause=pause, wait_for_peer=lambda: sleep(10))
        print(json.dumps(result, indent=2), flush=True)
        return result

    class NewEvidence(Exception):
        pass

    while True:
        previous = evidence_state(config, root) if wait_for_evidence else None
        reviews = evidence_state(config, root, include_work=False) if wait_for_evidence else None

        def wait_for_peer():
            sleep(10)
            pause()
            if wait_for_evidence and evidence_state(config, root, include_work=False) != reviews:
                raise NewEvidence

        try:
            result = worker(config, root, pause=pause, wait_for_peer=wait_for_peer)
        except NewEvidence:
            continue
        print(json.dumps(result, indent=2), flush=True)
        if result["stage"] == "complete" or not wait_for_evidence:
            return result
        # A file may have arrived while the worker was finishing another unit.
        # Poll metadata on review directories; reload native models only after a change.
        while evidence_state(config, root) == previous:
            pause()
            sleep(10)
        pause()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    for name in ("checkpoint", "vae", "text-encoder", "sim-config", "tracker-source",
                 "tracker-checkpoint", "evidence-dir"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--set", action="append", default=[], dest="overrides")
    parser.add_argument("--wait-for-evidence", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--wall-seconds", type=float)
    parser.add_argument("--stop-before-end-s", type=float, default=180)
    args = parser.parse_args(argv)
    if not math.isfinite(args.stop_before_end_s) or args.stop_before_end_s < 0:
        parser.error("Declare a finite nonnegative end margin")
    if args.wall_seconds is not None and (not math.isfinite(args.wall_seconds) or args.wall_seconds <= 0):
        parser.error("Declare a positive finite allocation duration")
    config = json.loads(args.config.read_text())
    native = config["native_backend"]
    for name in ("checkpoint", "vae", "text_encoder", "sim_config", "tracker_source",
                 "tracker_checkpoint", "evidence_dir"):
        path = getattr(args, name)
        if path is not None:
            native["vae_weights" if name == "vae" else name] = str(path.resolve())
    native.setdefault("evidence_dir", str((args.run_dir / "evidence").resolve()))
    native.setdefault("evaluation_readout", str((args.run_dir / "independent-readout").resolve()))
    native["overrides"] = [*native.get("overrides", []), *args.overrides]
    deadline = float(os.environ.get("SLURM_JOB_END_TIME", "inf"))
    if args.wall_seconds is not None:
        deadline = min(deadline, time.time() + args.wall_seconds)
    signals = []

    def stop(signum, frame):
        signals.append(signal.Signals(signum).name)

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
        signal.signal(sig, stop)

    def pause():
        if signals or time.time() >= deadline - args.stop_before_end_s:
            raise StudyPause(signals[-1] if signals else "allocation time margin")

    try:
        wait = args.wait_for_evidence if args.wait_for_evidence is not None else config.get("wait_for_evidence", False)
        if wait and not math.isfinite(deadline):
            parser.error("Waiting for evidence requires an allocation deadline or --wall-seconds")
        result = run_allocation(config, args.run_dir.resolve(), pause, wait_for_evidence=wait)
        if result["stage"] == "complete":
            return 0
        return 65 if result.get("machine_failures") or result["stage"] == "terminal_partial" else 75
    except StudyPause as exc:
        print(json.dumps(dict(stage="paused", reason=str(exc))), flush=True)
        return 75


if __name__ == "__main__":
    raise SystemExit(main())
