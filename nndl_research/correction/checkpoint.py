"""Portable adapter weights with deterministic identities and provenance."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

import torch

from .adapter import ResidualCorrector
from .native import INSERTION, PRAXIS_COMMIT


def _identity(weights, metadata):
    digest = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode())
    for name, tensor in sorted(weights.items()):
        digest.update(name.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _record(adapter, regime, revision, backbone_id):
    if regime not in {"L", "P", "LP"} or type(revision) is not int or revision < 0 or not backbone_id:
        raise ValueError("supply a source regime, nonnegative revision and checkpoint identifier")
    metadata = dict(version=1, praxis_commit=PRAXIS_COMMIT, insertion=INSERTION,
                    feature_dim=adapter.down.in_features, width=adapter.down.out_features,
                    regime=regime, revision=revision, backbone_id=backbone_id)
    weights = {k: v.detach().cpu() for k, v in adapter.state_dict().items()}
    identity = _identity(weights, metadata)
    return dict(metadata=metadata, weights=weights, identity=identity)


def adapter_identity(adapter, *, regime, revision, backbone_id):
    return _record(adapter, regime, revision, backbone_id)["identity"]


def save_adapter(path, adapter, *, regime, revision, backbone_id, exclusive=False):
    record = _record(adapter, regime, revision, backbone_id)
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        torch.save(record, temp)
        if exclusive:
            os.link(temp, path)
        else:
            os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return record["identity"]


def load_adapter(path, *, backbone_id, regime):
    record = torch.load(path, map_location="cpu", weights_only=True)
    weights, metadata = record["weights"], record["metadata"]
    expected = dict(version=1, praxis_commit=PRAXIS_COMMIT, insertion=INSERTION,
                    backbone_id=backbone_id, regime=regime)
    if any(metadata[k] != v for k, v in expected.items()):
        raise ValueError("adapter provenance differs from the requested configuration")
    if _identity(weights, metadata) != record["identity"]:
        raise ValueError("adapter checkpoint identity mismatch")
    adapter = ResidualCorrector(metadata["feature_dim"], metadata["width"]).to(weights["down.weight"].dtype)
    adapter.load_state_dict(weights, strict=True)
    return adapter, metadata, record["identity"]
