"""Run or resume a declared source experiment or an explicitly synthetic CPU fixture."""
import argparse
import importlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nndl_research.experiment import SyntheticBackend, run_experiment, synthetic_plan


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True, type=Path)
    p.add_argument("--plan", type=Path, help="Explicit source allocation and optimizer settings as JSON")
    p.add_argument("--synthetic", action="store_true", help="Run the CPU arithmetic fixture")
    p.add_argument("--native-backend", help="Qualified native backend module:factory")
    a = p.parse_args()
    if a.synthetic:
        if a.native_backend:
            p.error("Choose one backend")
        plan = json.loads(a.plan.read_text()) if a.plan else synthetic_plan()
        backend = SyntheticBackend(plan)
    else:
        if not a.native_backend or not a.plan:
            p.error("Native runs require --plan and --native-backend module:factory with verified scene replay, "
                    "native sampler replay and a qualified frozen tracker")
        module, sep, name = a.native_backend.partition(":")
        if not sep or not name:
            p.error("Use module:factory for the native backend")
        plan = json.loads(a.plan.read_text())
        backend = getattr(importlib.import_module(module), name)(plan)
        if backend.synthetic:
            p.error("The requested native factory returned a synthetic backend")
    print(json.dumps(run_experiment(plan, a.run_dir, backend), indent=2))


if __name__ == "__main__":
    main()
