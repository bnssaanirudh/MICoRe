#!/usr/bin/env python3
"""Reassemble the public V3.1 metrics archive and verify the expanded report."""
from pathlib import Path
import hashlib
import json
import os
import tempfile

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parent / "evidence"
NAME = "micore_v3_1_metrics.tar.gz"
PRIVATE = "data/micore_fast_cpu_evidence.tar.gz"

def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def main():
    layout = json.loads((EVIDENCE / "public_archive_layout.json").read_text(encoding="utf-8"))[NAME]
    dest = HERE / "data" / NAME
    if dest.exists():
        if digest(dest) != layout["original_sha256"]:
            raise SystemExit(f"Existing archive has wrong hash: {dest}")
    else:
        parts = EVIDENCE / (NAME + ".parts")
        temp = None
        try:
            with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as out:
                temp = Path(out.name)
                for name, expected in sorted(layout["parts"].items()):
                    part = parts / name
                    if digest(part) != expected:
                        raise ValueError(f"Part checksum mismatch: {name}")
                    with part.open("rb") as inp:
                        for chunk in iter(lambda: inp.read(1024 * 1024), b""):
                            out.write(chunk)
            if digest(temp) != layout["original_sha256"]:
                raise ValueError("Reassembled archive checksum mismatch")
            os.replace(temp, dest)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
    count = 0
    for line in (HERE / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, rel = line.split(maxsplit=1)
        rel = rel.strip().lstrip("*")
        p = HERE / rel
        if rel == PRIVATE and not p.exists():
            print(f"PRIVATE (not published): {rel}")
            continue
        if not p.is_file() or digest(p) != expected:
            raise SystemExit(f"Missing file or checksum mismatch: {rel}")
        count += 1
    print(f"PASS: {count} report asset checksums verified")

if __name__ == "__main__":
    main()
