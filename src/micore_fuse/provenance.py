"""Data verification and run provenance required by docs/protocol.md sections 1 and 10."""
import json
import subprocess
from pathlib import Path

from micore_fuse.data.manifest import sha256_file

ROOT = Path(__file__).resolve().parents[2]


def verify_manifest(name, root=ROOT):
    """Check every file listed in data/manifests/<name>.json against data/raw/<name>/; return the manifest's SHA-256."""
    manifest = root / "data" / "manifests" / f"{name}.json"
    for f in json.loads(manifest.read_text())["files"]:
        p = root / "data" / "raw" / name / f["path"]
        if not p.is_file():
            raise FileNotFoundError(f"{name}: missing {f['path']}; run experiments/fetch_data.py {name}")
        if p.stat().st_size != f["bytes"] or sha256_file(p) != f["sha256"]:
            raise ValueError(f"{name}: {f['path']} does not match its manifest")
    return sha256_file(manifest)


def provenance(*datasets, root=ROOT):
    """Verify the datasets a run reads and return what produced the result: commit, dirty flag, protocol hash, manifest hashes."""
    git = lambda *a: subprocess.run(["git", *a], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
    return {
        "git_commit": git("rev-parse", "HEAD"),
        # results/ is excluded: scripts write there, so it would mark every later run as dirty
        "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no", "--", ".", ":!results")),
        "protocol_sha256": sha256_file(root / "docs" / "protocol.md"),
        "manifests": {d: verify_manifest(d, root) for d in datasets},
    }
