"""Download the pinned Cosmos policy, tokenizer, and LIBERO scene assets."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

POLICY_REPO = "nvidia/Cosmos-Policy-LIBERO-Predict2-2B"
POLICY_REV = "cb689ec0e3347c13667d70a78a3447388f5c3bb8"
POLICY_FILES = {
    "Cosmos-Policy-LIBERO-Predict2-2B.pt": (3913017345, "8818528d8c9150cda0ddf8c711b0f221b21dac8ac379bd26d5690235954d33e2"),
    "libero_dataset_statistics.json": (2372, "5b119a98ad7824507ddff3c6c7507ca244261ee416dcfa623876702160c580d3"),
    "libero_t5_embeddings.pkl": (41957938, "8a03499676c6c196127c577144b9fd09bb02c30f9caf058adbcef09bb99ad8f5"),
}
TOKENIZER_REPO = "nvidia/Cosmos-Predict2-2B-Video2World"
TOKENIZER_REV = "f50c09f5d8ab133a90cac3f4886a6471e9ba3f18"
TOKENIZER_SHA256 = "38071ab59bd94681c686fa51d75a1968f64e470262043be31f7a094e442fd981"
TOKENIZER_BYTES = 507609880
ASSETS_REPO = "jadechoghari/libero-assets"
ASSETS_REV = "90001343cb134b7e26e18fde0fa2416f3ed6e6a3"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    from huggingface_hub import hf_hub_download, snapshot_download

    root = args.root.resolve()
    policy = root / "models" / "policy"
    policy.mkdir(parents=True, exist_ok=True)
    files = []
    for name, (size, expected_hash) in POLICY_FILES.items():
        print("Staging policy file:", name, flush=True)
        path = Path(hf_hub_download(POLICY_REPO, name, revision=POLICY_REV, local_dir=policy))
        digest = sha256(path)
        if path.stat().st_size != size or digest != expected_hash:
            raise RuntimeError(f"The policy file differs from the pinned NVIDIA release: {name}")
        files.append({"path": str(path.relative_to(root)), "bytes": path.stat().st_size, "sha256": digest})
    print("Staging the authorized image tokenizer.", flush=True)
    path = root / "models" / "tokenizer" / "tokenizer" / "tokenizer.pth"
    if not path.exists():
        path = Path(hf_hub_download(TOKENIZER_REPO, "tokenizer/tokenizer.pth", revision=TOKENIZER_REV,
                                    local_dir=root / "models" / "tokenizer"))
    # Authorized browser downloads can be staged here when the cluster token has
    # narrower permissions. The pinned repository's LFS identity still applies.
    digest = sha256(path)
    if path.stat().st_size != TOKENIZER_BYTES or digest != TOKENIZER_SHA256:
        raise RuntimeError("The image tokenizer differs from the pinned NVIDIA release.")
    files.append({"path": str(path.relative_to(root)), "bytes": path.stat().st_size, "sha256": digest})
    print("Staging LIBERO scene assets.", flush=True)
    snapshot_download(ASSETS_REPO, revision=ASSETS_REV, local_dir=root / "models" / "libero-assets", max_workers=4)
    assets = root / "models" / "libero-assets"
    for path in sorted(assets.rglob("*")):
        if path.is_file() and ".cache" not in path.relative_to(assets).parts:
            files.append({"path": str(path.relative_to(root)), "bytes": path.stat().st_size, "sha256": sha256(path)})
    manifest = {"policy": {"repo": POLICY_REPO, "revision": POLICY_REV},
                "tokenizer": {"repo": TOKENIZER_REPO, "revision": TOKENIZER_REV},
                "assets": {"repo": ASSETS_REPO, "revision": ASSETS_REV}, "files": files}
    destination = root / "assets-manifest.json"
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(destination)
    print("Verified staged files:", len(files), flush=True)


if __name__ == "__main__":
    main()
