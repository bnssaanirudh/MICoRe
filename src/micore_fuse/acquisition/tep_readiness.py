"""Metadata-only readiness audit; never opens decoded sensor values or authorises fitting."""
import hashlib
import json
from pathlib import Path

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
OLD = {"training": list(range(1, 51)), "testing": list(range(1, 201))}
CLASSES = [i for i in range(21) if i not in (3, 9, 15)]


def candidate_register():
    # Conservative cross-source AND cross-class run-number exclusion/grouping.
    return {
        "train": {"source": "training", "runs": list(range(201, 351))},
        "development": {"source": "training", "runs": list(range(351, 401))},
        "calibration": {"source": "testing", "runs": list(range(401, 451))},
        "test": {"source": "testing", "runs": list(range(451, 501))},
    }


def validate_register(groups):
    roles = {"train": "training", "development": "training",
             "calibration": "testing", "test": "testing"}
    if set(groups) != set(roles):
        raise ValueError("missing or unexpected partition")
    seen = set()
    prior = set().union(*map(set, OLD.values()))
    for role, source in roles.items():
        group = groups[role]
        runs = group["runs"]
        if group["source"] != source or not runs:
            raise ValueError("wrong source or empty partition")
        if any(type(r) is not int or not 1 <= r <= 500 for r in runs):
            raise ValueError("invalid run identifier")
        ids = set(runs)
        if len(ids) != len(runs) or ids & (prior | seen):
            raise ValueError("duplicate, overlapping or previously used run")
        seen.update(ids)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def audit(root=ROOT):
    root = Path(root)
    manifest = root / "data/manifests/tep_rieth2017.json"
    spec = json.loads(manifest.read_text())
    raw = root / "data/raw/tep_rieth2017"
    derived = root / "data/derived/tep_rieth2017"
    checks = {}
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
        checks[name] = {"raw_manifest_match": raw_ok,
                        "converted_metadata_and_size_match": converted_ok}
    groups = candidate_register()
    validate_register(groups)
    return {
        "status": "candidate_only_not_authorised_for_training",
        "manifest_sha256": sha256(manifest),
        "previously_used_run_numbers": OLD,
        "candidate_groups": groups,
        "included_classes": CLASSES,
        "checks": checks,
        "local_file_checks_pass": all(all(v.values()) for v in checks.values()),
        "blockers": ["First-party release and seed identity verification",
                     "Metadata-only run inventory and duplicate/seed audit",
                     "Conversion provenance and independent-unit assumptions",
                     "Commit separate research protocol before fitting"],
    }


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, sort_keys=True))
