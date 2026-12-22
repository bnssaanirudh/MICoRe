"""Metadata-only readiness audit; never opens decoded sensor values or authorises fitting."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXPECTED_FILES = {
    "TEP_FaultFree_Training": 250_000,
    "TEP_FaultFree_Testing": 480_000,
    "TEP_Faulty_Training": 5_000_000,
    "TEP_Faulty_Testing": 9_600_000,
}
COLUMNS = {"faultNumber", "simulationRun", "sample"} | {
    f"xmeas_{i}" for i in range(1, 42)
} | {f"xmv_{i}" for i in range(1, 12)}
# Numeric groups from both source files are conservatively excluded globally.
# Old V8 and AMD V1-V6 together cover 1-350 and 451-500; 351-450 were reserved
# by the AMD campaigns. Exclusion is not evidence that every reserved group ran.
OLD = {"fixed_v8": list(range(1, 201)),
       "amd_fit_development": list(range(201, 351)),
       "amd_reserved_calibration": list(range(351, 451)),
       "amd_protected": list(range(451, 501))}
CLASSES = [i for i in range(21) if i not in (3, 9, 15)]


def candidate_register():
    """Withdraw old split; no eligible existing numeric group is presumed fresh."""
    return {role: {"source": None, "runs": []}
            for role in ("train", "development", "calibration", "test")}


def validate_register(groups):
    """Existing Rieth source cannot be automatically approved as new confirmation."""
    if set(groups) != {"train", "development", "calibration", "test"}:
        raise ValueError("missing or unexpected partition")
    prior = set().union(*map(set, OLD.values()))
    for group in groups.values():
        runs = group["runs"]
        if not runs or group["source"] not in ("training", "testing"):
            raise ValueError("no verified fresh independent partition")
        if any(type(r) is not int or not 1 <= r <= 500 or r in prior for r in runs):
            raise ValueError("previously used or reserved numeric group; require new cohort")
    raise ValueError("fresh cohort must have independent provenance and separate protocol")

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def inventory_grid(path, columns, *, faults, runs, samples, chunk_size=250_000):
    """Check every key in the released metadata grid, without reading signal columns."""
    metadata = ("faultNumber", "simulationRun", "sample")
    if any(columns.count(name) != 1 for name in metadata):
        raise ValueError("missing or ambiguous metadata column")
    if min(runs, samples, chunk_size) < 1 or not faults:
        raise ValueError("invalid grid dimensions")
    low, high = faults[0], faults[-1]
    if tuple(faults) != tuple(range(low, high + 1)):
        raise ValueError("expected a contiguous set of faults")
    nrow = len(faults) * runs * samples
    if path.stat().st_size != len(columns) * nrow * 4:
        raise ValueError("converted file size disagrees with metadata grid")
    seen = np.zeros(nrow, dtype=bool)
    views = [
        np.memmap(path, dtype="<f4", mode="r", offset=columns.index(name)*nrow*4,
                  shape=(nrow,))
        for name in metadata
    ]
    for start in range(0, nrow, chunk_size):
        blocks = [v[start:start + chunk_size] for v in views]
        for block, (lo, hi) in zip(blocks, ((low, high), (1, runs), (1, samples)), strict=True):
            if not (np.isfinite(block).all() and (block >= lo).all()
                    and (block <= hi).all() and (block == np.floor(block)).all()):
                raise ValueError("nonintegral, nonfinite or out-of-range metadata key")
        f, r, t = (a.astype(np.int64) for a in blocks)
        keys = ((f - low) * runs + (r - 1)) * samples + (t - 1)
        unique = np.unique(keys)
        if unique.size != keys.size or seen[unique].any():
            raise ValueError("duplicate metadata key; the grid is incomplete")
        seen[unique] = True
    if not seen.all():
        raise ValueError("incomplete metadata grid")
    return {"groups": len(faults) * runs, "rows": nrow, "samples_per_group": samples}


def audit(root=ROOT):
    root = Path(root)
    manifest = root / "data/manifests/tep_rieth2017.json"
    spec = json.loads(manifest.read_text())
    raw = root / "data/raw/tep_rieth2017"
    derived = root / "data/derived/tep_rieth2017"
    checks = {}
    inventories = {}
    entries = {e["path"]: e for e in spec["files"]}
    for name, nrow in EXPECTED_FILES.items():
        path = raw / (name + ".RData")
        entry = entries.get(path.name)
        meta, binary = derived / (name + ".json"), derived / (name + ".f32")
        raw_ok = bool(entry and path.is_file()
                      and path.stat().st_size == entry["bytes"]
                      and sha256(path) == entry["sha256"])
        converted_ok = False
        if meta.is_file() and binary.is_file():
            try:
                m = json.loads(meta.read_text())
                cols = m["columns"]
                converted_ok = (m["nrow"] == nrow and len(cols) == len(COLUMNS)
                                and set(cols) == COLUMNS
                                and binary.stat().st_size == nrow * len(cols) * 4)
            except (ValueError, TypeError, KeyError):
                pass
        if raw_ok and converted_ok:
            try:
                inventories[name] = inventory_grid(
                    binary, cols, faults=(0,) if "FaultFree" in name else tuple(range(1, 21)),
                    runs=500, samples=500 if name.endswith("_Training") else 960,
                )
            except (OSError, ValueError) as exc:
                inventories[name] = {"error": str(exc)}
        else:
            inventories[name] = {"status": "not_checked"}
        checks[name] = {"raw_manifest_match": raw_ok,
                        "converted_metadata_and_size_match": converted_ok,
                        "metadata_grid_match": "groups" in inventories[name]}
    groups = candidate_register()
    return {
        "status": "withdrawn_candidate_no_approved_fresh_cohort",
        "manifest_sha256": sha256(manifest),
        "previously_used_run_numbers": OLD,
        "candidate_groups": groups,
        "included_classes": CLASSES,
        "checks": checks,
        "metadata_inventory": inventories,
        "local_file_checks_pass": all(all(v.values()) for v in checks.values()),
        "blockers": ["D-050 verified shared seeds; existing numeric groups used or reserved by old studies",
                     "Obtain independently sourced and audited fresh cohort; no reuse of protected seeds",
                     "Run inventory against checksum-verified local converted files",
                     "Conversion provenance and independent-unit assumptions",
                     "Commit separate research protocol before fitting"],
    }


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, sort_keys=True))
