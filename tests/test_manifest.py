import hashlib
import zipfile

import pytest

from micore_fuse.data.manifest import build_manifest, fetch, safe_extract, sha256_file


def test_sha256_matches_hashlib(tmp_path):
    p = tmp_path / "a.bin"
    p.write_bytes(b"abc")
    assert sha256_file(p) == hashlib.sha256(b"abc").hexdigest()


def test_build_manifest_lists_files_sorted_with_sizes(tmp_path):
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "y.csv").write_bytes(b"12")
    (tmp_path / "x.csv").write_bytes(b"1")
    (tmp_path / ".DS_Store").write_bytes(b"junk")
    files = build_manifest(tmp_path)
    assert [f["path"] for f in files] == ["b/y.csv", "x.csv"]
    assert files[0]["bytes"] == 2
    assert files[1]["sha256"] == hashlib.sha256(b"1").hexdigest()


def test_fetch_verifies_md5_and_size(tmp_path):
    src = tmp_path / "src.zip"
    src.write_bytes(b"payload")
    dest = tmp_path / "out" / "src.zip"
    info = fetch(src.as_uri(), dest, md5=hashlib.md5(b"payload").hexdigest(), size=7)
    assert dest.read_bytes() == b"payload"
    assert info["sha256"] == hashlib.sha256(b"payload").hexdigest()


def test_fetch_rejects_wrong_md5_and_leaves_no_file(tmp_path):
    src = tmp_path / "src.zip"
    src.write_bytes(b"payload")
    dest = tmp_path / "out" / "src.zip"
    with pytest.raises(ValueError, match="MD5"):
        fetch(src.as_uri(), dest, md5="0" * 32)
    assert not dest.exists()


def test_safe_extract_skips_mac_junk_and_rejects_traversal(tmp_path):
    good = tmp_path / "good.zip"
    with zipfile.ZipFile(good, "w") as z:
        z.writestr("data/a.csv", "1")
        z.writestr("__MACOSX/data/._a.csv", "x")
        z.writestr("data/.DS_Store", "x")
    out = tmp_path / "out"
    safe_extract(good, out)
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()) == ["data/a.csv"]

    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("../evil.txt", "x")
    with pytest.raises(ValueError, match="outside"):
        safe_extract(bad, tmp_path / "out2")
