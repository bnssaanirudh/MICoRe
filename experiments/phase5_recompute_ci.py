"""D-035: recompute the Chambers development contrast intervals with the corrected recording-clustered bootstrap.

The phase 5 run stratified by class even where a class has one development recording (11 of 20 classes), which froze those
recordings in every resample and narrowed the intervals. Point estimates are unchanged; only the intervals are recomputed,
from the per-recording utilities already in results/phase5/development_chambers.json (same `bootstrap` stream and order).
LiU-ICE has no single-recording class, so its intervals were already correct.
Output: results/phase5/development_chambers_ci.json
"""
import json
from pathlib import Path

import numpy as np

from micore_fuse.provenance import provenance
from micore_fuse.splits import stream
from micore_fuse.stats import cluster_boot

ROOT = Path(__file__).resolve().parents[1]
r = json.loads((ROOT / "results/phase5/development_chambers.json").read_text())["chambers"]
dev = sorted(json.loads((ROOT / "results/protocol/splits.json").read_text())["chambers"]["development"])  # = np.unique order
rec_class = np.searchsorted(r["classes"], [n.rsplit("_", 1)[0] for n in dev])
U = {n: np.array(v["per_recording_utility"]) for n, v in r["gates"].items()}
assert all(len(u) == len(dev) for u in U.values())
rng, out = stream("bootstrap"), {}
for name in r["contrasts_beta2"]:  # same order as the phase 5 run
    a, b = name.split("-", 1)
    dist = cluster_boot(U[a] - U[b], rec_class, rng)
    out[name] = {"mean": float((U[a] - U[b]).mean()), "ci95": [float(np.percentile(dist, 2.5)), float(np.percentile(dist, 97.5))],
                 "ci95_phase5_run": r["contrasts_beta2"][name]["ci95"]}
    assert np.isclose(out[name]["mean"], r["contrasts_beta2"][name]["mean"])
dest = ROOT / "results/phase5/development_chambers_ci.json"
dest.write_text(json.dumps({"provenance": provenance("chambers_lt_interventions_standard_v1"), "contrasts_beta2": out}, indent=1) + "\n")
for n, v in out.items():
    print(f"{n:8s} {v['mean']:+.4f} new {np.round(v['ci95'], 4)} old {np.round(v['ci95_phase5_run'], 4)}")
