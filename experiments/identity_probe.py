"""Gate A item 5: recording-identity probe on Causal Chambers (docs/protocol.md section 9).

Can a classifier tell recordings apart from features that carry no class signal?
Non-physical features: v_board, v_reg. Informational: the physical sensors S∪G.
Pairs: (a) first vs second half of uniform_reference; (b) two recordings of the same target.
Accuracy is 5-fold stratified cross-validated; chance is 0.5. Flag threshold 0.60 (non-physical).
Output: results/protocol/identity_probe.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

from micore_fuse.leakage import G, S
from micore_fuse.provenance import provenance
from micore_fuse.splits import chambers_split, stream

ROOT = Path(__file__).resolve().parents[1]
PROV = provenance("chambers_lt_interventions_standard_v1")
RAW = next((ROOT / "data/raw/chambers_lt_interventions_standard_v1").rglob("uniform_reference.csv")).parent
NONPHYS, PHYS, THRESH = ["v_board", "v_reg"], S + G, 0.60
seed = int(stream("identity_probe").integers(2**31))


def acc(a, b, cols):
    X = np.vstack([a[cols], b[cols]])
    y = np.r_[np.zeros(len(a)), np.ones(len(b))]
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    return float(cross_val_score(HistGradientBoostingClassifier(max_iter=100, random_state=seed), X, y, cv=cv).mean())


ref = pd.read_csv(RAW / "uniform_reference.csv").sort_values("timestamp")
half = len(ref) // 2
res = {"threshold": THRESH, "reference_halves": {k: acc(ref.iloc[:half], ref.iloc[half:], c) for k, c in (("nonphysical", NONPHYS), ("physical", PHYS))}, "same_target": []}

names = [p.stem.removeprefix("uniform_") for p in RAW.glob("uniform_*.csv")]
dev, test = chambers_split(names)
by_t = {}
for n in dev + test:
    by_t.setdefault(n.rsplit("_", 1)[0], []).append(n)
for t, runs in sorted(by_t.items()):
    runs.sort(key=lambda n: ["weak", "mid", "strong"].index(n.rsplit("_", 1)[1]))
    a, b = (pd.read_csv(RAW / f"uniform_{r}.csv") for r in runs[-2:])  # two strongest strengths of the target
    res["same_target"].append({"target": t, "runs": runs[-2:], "nonphysical": acc(a, b, NONPHYS)})

np_acc = [r["nonphysical"] for r in res["same_target"]]
res["summary"] = {
    "reference_nonphysical": res["reference_halves"]["nonphysical"],
    "same_target_nonphysical_max": max(np_acc),
    "same_target_nonphysical_mean": float(np.mean(np_acc)),
    "targets_flagged": [r["target"] for r in res["same_target"] if r["nonphysical"] > THRESH],
}
res["provenance"] = PROV
dest = ROOT / "results/protocol/identity_probe.json"
dest.write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps(res["summary"], indent=1), res["reference_halves"])
