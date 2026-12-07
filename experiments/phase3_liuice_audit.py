"""Tasks 3.1-3.3, LiU-ICE (exploratory): matched f0/f1 baselines under the 5 locked grouped folds, and the disagreement audit.

f0 uses S0, f1 uses S0 + yTic (D-022). Folds come from results/protocol/splits.json; every window of a recording shares its fold.
Output: results/phase3/liuice_audit.json
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from micore_fuse.baselines import FAMILIES_SCALED, block_f1, select
from micore_fuse.data.liuice import G, S0, feature_names, recording_windows
from micore_fuse.leakage import LIUICE_INPUTS, check_inputs
from micore_fuse.provenance import provenance

ROOT = Path(__file__).resolve().parents[1]
PROV = provenance("liuice_trainingdata_2027")
M_MIN, MIN_RECORDINGS = 20, 2

rec = json.loads((ROOT / "results/protocol/splits.json").read_text())["liuice"]["recordings"]
df = pd.concat([recording_windows(r) for r in sorted(rec)], ignore_index=True)
fold = df["recording"].map({r: v["fold"] for r, v in rec.items()}).to_numpy()
y = df["class"].to_numpy()
cols0, cols1 = feature_names(S0), feature_names(S0 + G)
check_inputs(S0 + G, LIUICE_INPUTS)
n_win = df.groupby("recording")["recording"].transform("size").to_numpy()
w = (1 / n_win) / (1 / n_win).mean()  # every recording carries equal total weight

fam_out, oof = {}, {}
for fam in FAMILIES_SCALED:
    l0, c0, P0, _ = select(fam, df[cols0].to_numpy(), y, fold, w, FAMILIES_SCALED)
    l1, c1, P1, _ = select(fam, df[cols1].to_numpy(), y, fold, w, FAMILIES_SCALED)
    p0, p1 = c0[P0.argmax(1)], c1[P1.argmax(1)]
    fam_out[fam] = {"f0": l0, "f1": l1, "f0_macro_f1": block_f1(y, p0, fold), "f1_macro_f1": block_f1(y, p1, fold),
                    "disagreement_rate": float((p0 != p1).mean())}
    oof[fam] = (p0, p1)
primary = max(fam_out, key=lambda f: fam_out[f]["f1_macro_f1"])
p0, p1 = oof[primary]

pairs = defaultdict(lambda: {"events": 0, "recordings": set(), "corrections": 0, "flips": 0, "neutral": 0})
for k in np.flatnonzero(p0 != p1):
    d = pairs[tuple(sorted((p0[k], p1[k])))]
    d["events"] += 1
    d["recordings"].add(df["recording"].iat[k])
    d["corrections" if p1[k] == y[k] else "flips" if p0[k] == y[k] else "neutral"] += 1

out = {
    "windows": int(len(df)), "recordings": len(rec), "classes": sorted(set(y)),
    "window_counts_by_class": {c: int((y == c).sum()) for c in sorted(set(y))},
    "families": fam_out, "primary_family": primary,
    "events": int((p0 != p1).sum()),
    "pairs": [{"pair": list(p), "events": d["events"], "recordings": len(d["recordings"]), "corrections": d["corrections"],
               "flips": d["flips"], "neutral": d["neutral"],
               "eligible": d["events"] >= M_MIN and len(d["recordings"]) >= MIN_RECORDINGS} for p, d in sorted(pairs.items())],
    "provenance": PROV,
}
dest = ROOT / "results/phase3/liuice_audit.json"
dest.write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps({k: v for k, v in out.items() if k != "provenance"}, indent=1))
