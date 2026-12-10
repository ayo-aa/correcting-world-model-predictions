"""Fetch the pinned CoTracker3 source and weights into a project-local cache."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import urllib.request


def fetch(url, path, expected):
    if path.exists():
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Existing file hash differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        temp = Path(out.name)
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                while block := response.read(1024 * 1024):
                    out.write(block)
            out.flush()
            if sha256(temp.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Downloaded file hash differs: {path}")
            # Keep an existing verified artifact intact if two preparers finish together.
            import os
            try:
                os.link(temp, path)
            except FileExistsError:
                if sha256(path.read_bytes()).hexdigest() != expected:
                    raise
        finally:
            temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path(".runtime/cotracker"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    spec = json.loads((root/"nndl_research/tracker_spec.json").read_text())
    for name, digest in spec["source_sha256"].items():
        url = f"https://raw.githubusercontent.com/facebookresearch/co-tracker/{spec['source_commit']}/{name}"
        fetch(url, args.directory/name, digest)
    url = f"https://huggingface.co/facebook/cotracker3/resolve/{spec['checkpoint_revision']}/{spec['checkpoint_file']}"
    fetch(url, args.directory/spec["checkpoint_file"], spec["checkpoint_sha256"])
    print(f"Verified pinned tracker source and checkpoint in {args.directory}")


if __name__ == "__main__":
    main()
