import json

import pytest

from micore_fuse.data.manifest import build_manifest
from micore_fuse.provenance import verify_manifest


def _setup(tmp_path):
    raw = tmp_path / "data" / "raw" / "ds"
    raw.mkdir(parents=True)
    (raw / "a.csv").write_text("1,2\n")
    (tmp_path / "data" / "manifests").mkdir(parents=True)
    (tmp_path / "data" / "manifests" / "ds.json").write_text(json.dumps({"files": build_manifest(raw)}))
    return raw


def test_verify_passes_then_catches_edit_and_missing_file(tmp_path):
    raw = _setup(tmp_path)
    assert len(verify_manifest("ds", tmp_path)) == 64
    (raw / "a.csv").write_text("1,3\n")
    with pytest.raises(ValueError, match="does not match"):
        verify_manifest("ds", tmp_path)
    (raw / "a.csv").unlink()
    with pytest.raises(FileNotFoundError, match="missing"):
        verify_manifest("ds", tmp_path)
