"""Test short reads, file corruption, descriptor lifetime and inventory checks."""
from pathlib import Path
import io
import hashlib
import json
import os
import pytest

import sequential_weights as s


def test_verified_short_blocks():
    data = bytes(range(97))
    dst = bytearray(len(data))
    check = hashlib.sha256(data).hexdigest()
    s.read_verified(io.BytesIO(data), dst, check, 7)
    assert dst == data
    with pytest.raises(OSError):
        s.read_verified(io.BytesIO(data[:-1]), dst, check)
    for wrong in [data+b"!", data[::-1]]:
        with pytest.raises(ValueError):
            s.read_verified(io.BytesIO(wrong), dst, check)


def test_manifest_matches_index(tmp_path):
    path = tmp_path/"model.safetensors.index.json"
    path.write_text(json.dumps({"weight_map": {"a": "first", "b": "second", "c": "second"}}))
    checksum = hashlib.sha256(b"a").hexdigest()
    record = tmp_path/"SHA256SUMS"
    record.write_text(checksum+"  first\n")
    with pytest.raises(ValueError):
        s.manifest(tmp_path)
    record.write_text(checksum+"  first\n"+checksum+"  second\n")
    assert s.manifest(tmp_path) == {tmp_path/x: checksum for x in ("first", "second")}
    record.write_text(record.read_text()+checksum+"  ../first\n")
    with pytest.raises(ValueError):
        s.manifest(tmp_path)


@pytest.mark.skipif(not hasattr(os, "memfd_create"), reason="Linux uses anonymous memory files")
def test_releases_file_descriptor(tmp_path):
    path = tmp_path/"fixture"
    path.write_bytes(bytes(range(97)))
    check = hashlib.sha256(path.read_bytes()).hexdigest()
    with s.local_file(path, check) as fd:
        assert fd.read_bytes() == path.read_bytes()
    assert not fd.exists()
