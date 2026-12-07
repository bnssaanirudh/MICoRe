"""Task 2.8: write the locked recording splits to results/protocol/splits.json (see docs/protocol.md)."""
import json
from pathlib import Path

from micore_fuse.provenance import verify_manifest
from micore_fuse.splits import MASTER_SEED, chambers_split, liuice_class, liuice_folds

ROOT = Path(__file__).resolve().parents[1]
# Verified, but no provenance block: splits.json is frozen and its SHA-256 is recorded in D-024.
verify_manifest("chambers_lt_interventions_standard_v1")
verify_manifest("liuice_trainingdata_2027")
ch = [p.stem.removeprefix("uniform_") for p in (ROOT / "data/raw/chambers_lt_interventions_standard_v1").rglob("uniform_*.csv")]
dev, test = chambers_split(ch)
assert (len(dev), len(test)) == (29, 20), (len(dev), len(test))

li = sorted(p.stem for p in (ROOT / "data/raw/liuice_trainingdata_2027").rglob("*.csv"))
assert len(li) == 41
folds = liuice_folds(li)

out = {
    "master_seed": MASTER_SEED,
    "chambers": {"development": dev, "test": test},
    "liuice": {"recordings": {r: {"class": liuice_class(r), "fold": folds[r]} for r in li}},
    "pairs": "Held-out pairs follow from the support audit on development data (protocol section 4); that list is committed before any test recording is opened.",
}
dest = ROOT / "results/protocol/splits.json"
dest.parent.mkdir(parents=True, exist_ok=True)
dest.write_text(json.dumps(out, indent=1) + "\n")
print(len(dev), len(test), sorted(set(folds.values())), [sum(f == k for f in folds.values()) for k in range(5)])
