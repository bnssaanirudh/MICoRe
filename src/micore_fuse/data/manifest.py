"""Download, verify, extract and inventory raw datasets."""
import hashlib
import json
import os
import urllib.request
import zipfile
from pathlib import Path

JUNK = ("__MACOSX/", ".DS_Store")


def _digest(path, algo):
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_file(path):
    return _digest(path, "sha256")


def _is_junk(name):
    return name.startswith(JUNK[0]) or f"/{JUNK[0]}" in name or name.rsplit("/", 1)[-1] == JUNK[1]


def build_manifest(root):
    """Every regular file under root (junk excluded), sorted, with size and SHA-256."""
    root = Path(root)
    files = sorted(p for p in root.rglob("*") if p.is_file() and not _is_junk(p.relative_to(root).as_posix()))
    return [
        {"path": p.relative_to(root).as_posix(), "bytes": p.stat().st_size, "sha256": sha256_file(p)}
        for p in files
    ]


def fetch(url, dest, md5=None, size=None):
    """Download url to dest; verify size and MD5 when given. On mismatch nothing is left at dest."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "micore-fuse-data-fetch/0.1"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        for chunk in iter(lambda: r.read(1 << 20), b""):
            f.write(chunk)
    got_size, got_md5 = tmp.stat().st_size, _digest(tmp, "md5")
    if size is not None and got_size != size:
        tmp.unlink()
        raise ValueError(f"size mismatch for {url}: expected {size}, got {got_size}")
    if md5 is not None and got_md5 != md5:
        tmp.unlink()
        raise ValueError(f"MD5 mismatch for {url}: expected {md5}, got {got_md5}")
    os.replace(tmp, dest)
    return {"url": url, "bytes": got_size, "md5": got_md5, "sha256": sha256_file(dest)}


def safe_extract(archive, out_dir):
    """Extract a ZIP, skipping macOS junk; refuse members that would land outside out_dir."""
    out_dir = Path(out_dir).resolve()
    with zipfile.ZipFile(archive) as z:
        for m in z.infolist():
            if m.is_dir() or _is_junk(m.filename):
                continue
            target = (out_dir / m.filename).resolve()
            if not target.is_relative_to(out_dir):
                raise ValueError(f"archive member {m.filename!r} would extract outside {out_dir}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(m) as src, open(target, "wb") as dst:
                dst.write(src.read())


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    os.replace(tmp, path)
