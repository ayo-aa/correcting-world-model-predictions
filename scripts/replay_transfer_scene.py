"""Verify a paired record with a clean simulator and optionally save a verified copy."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    parser.add_argument("--verified-output", type=Path, help="New directory for the scene-verified record")
    args = parser.parse_args()
    from nndl_research.scene_replay import replay_saved_scene
    from nndl_research.data import save_record
    verified = replay_saved_scene(args.record)
    if args.verified_output:
        save_record(args.verified_output, verified)
    print(f"Verified scene replay for {len(verified.arrays['executed_row'])} commands. "
          f"Sampling status is {verified.metadata['sampling_status']}.")


if __name__ == "__main__":
    main()
