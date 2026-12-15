# Reproduction and preservation

## CPU evidence verification
Run the three commands in the extension README. The verifier checks all available compact archive SHA-256 hashes, the full metric manifests for V3.1/V4/V5/V6, the frozen protocol and V6 source hash, disjoint numeric groups, 1,873 completed jobs, 360 protected combinations, exact budgets and 3,038 unchanged exploratory files. The V1-derived archive is a JSON/text subset, so its original full manifest cannot certify omitted files. The original V1 CPU archive is private; the public JSON subset is independently hashed. The V3.1 archive is reconstructed in memory from three parts, whose SHA-256 and reconstructed original digest are checked.

To recover the original V3.1 tar.gz as a standalone file, use Python from this directory:

```python
from pathlib import Path
import hashlib, json
e = Path("evidence")
name = "micore_v3_1_metrics.tar.gz"
layout = json.loads((e / "public_archive_layout.json").read_text())[name]
data = b"".join((e / (name + ".parts") / p).read_bytes()
                for p in sorted(layout["parts"]))
assert hashlib.sha256(data).hexdigest() == layout["original_sha256"]
(e / name).write_bytes(data)
```

This extra file need not be committed. The verifier does not require it.

## Full model reproduction
Original staging repository commit recorded by the campaign: `0baee71b52cf28458704e2e13d9ed91791861646`; verify it against the server checkout. Archived source packages in `source/` retain their original layouts. Stage the FAST campaign first, then the later scripts in its working directory as required by the per-version readmes. V6 depends on the V3/V5 results, scaler, prepared data, V5 checkpoints and staged hydraulic archive. Absolute `/root` paths are intentional; reproduce in an equivalent environment or record path-only changes. CPU-side analysis requires no GPU; full campaign training needs the original dependencies and appropriate compute.

V6 source before MIOpen patch: `6fbe43c73263e3e98f032b1471c1e0dcb68f95b262f481b90cf3ce2d762a82f1`. Patched: `3446d5cd320e14726ea9965ad208c029ce08670bf456edbed1b5f687afc57a7d`. Both versions are archived. The patch adds `contiguous()` to two GRU hidden-state slices; exact migration record is `evidence/MIOPEN_PATCH.json`. Frozen protocol SHA-256: `1be660279ac07f7dedfbec95aa3d4a0c268ee4ec822a90d2c674b41d934305d9`. Frozen run SHA-256: `185526e32e5c48fb4431893d169edb78b7e09902cfed21d5f601d3d7542fa8c6`.

The V6 source hash matches the recorded run. Other archived code snapshots are the available local campaign packages; compare against exact executed server sources and environment before asserting complete training reproducibility. Preserve 144 V6 checkpoint files and 1,728 V6 raw traces, plus earlier campaign files, privately. See `BACKUP_REQUIRED.md`.

## Data and inference scope
The TEP benchmark is the published Rieth et al. simulator dataset (DOI 10.7910/DVN/6C3JR1). V6 uses separate numeric groups for FIT 201–300, GATE 301–325, DEV 326–350 and protected 451–500. Numeric groups 351–450 are unused in V6; earlier IDs 1–200 are excluded from this V6 protocol. The original V8 risk-certificate split is different and remains unchanged. Physical benchmarks are Causal Chambers, LiU-ICE and UCI hydraulic system data. Refer to original repository dataset manifests, staged inventories and `evidence/physical_inventory.json`; verify rights, feature whitelists and physical recording-level splits before submission. The hydraulic source archive hash is recorded in V6 `run.json`. No claim of independent cross-fault simulator seeds, external validation, mechanistic process equations or certified joint reliability follows from this extension.
