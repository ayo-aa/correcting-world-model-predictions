"""Audit native sampling replay for one saved transfer decision."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("record", "checkpoint", "vae", "adapter", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--backbone-id", required=True)
    parser.add_argument("--regime", choices=["L", "P", "LP"], required=True)
    args = parser.parse_args()
    from nndl_research.correction.native import verify_native_sources
    verify_native_sources()
    from nndl_research.data import load_record, save_record
    from nndl_research.correction import load_adapter
    from nndl_research.correction.record_replay import load_native_record_replay, audit_sampling

    if args.output.exists():
        raise FileExistsError(args.output)
    record = load_record(args.record)
    adapter, m, _ = load_adapter(args.adapter, backbone_id=args.backbone_id, regime=args.regime)
    bridge = load_native_record_replay(record, checkpoint=args.checkpoint, vae_path=args.vae, tracker=None,
                                       backbone_id=args.backbone_id, regime=args.regime, revision=m["revision"])
    audited = audit_sampling(record, adapter.to(bridge.policy.device), bridge)
    save_record(args.output, audited)
    print(f"Verified both native cameras and returned commands. Saved {args.output}")


if __name__ == "__main__":
    main()
