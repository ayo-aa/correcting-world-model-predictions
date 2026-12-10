"""Validate one paired decision from the repository checkout."""
import argparse
from pathlib import Path
import sys
from zipfile import BadZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nndl_research.data import load_record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    parser.add_argument("--require-replay", action="store_true")
    args = parser.parse_args()
    try:
        record = load_record(args.record, require_replay=args.require_replay)
    except (ValueError, OSError, KeyError, BadZipFile) as error:
        parser.exit(1, f"Invalid record: {error}\n")
    print(f"Validated {record.metadata['attempt_id']} with {len(record.arrays['executed_row'])} executed rows.")


if __name__ == "__main__":
    main()
