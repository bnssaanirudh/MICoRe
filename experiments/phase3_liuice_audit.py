"""Tasks 3.1-3.3, LiU-ICE (exploratory): matched f0/f1 baselines under the 5 locked grouped folds, and the disagreement audit.

f0 uses S0, f1 uses S0 + yTic (D-022). Folds come from results/protocol/splits.json; every window of a recording shares its fold.
Output: results/phase3/liuice_audit.json
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from micore_fuse.pipeline import liuice_oof
from micore_fuse.provenance import provenance

ROOT = Path(__file__).resolve().parents[1]
PROV = provenance("liuice_trainingdata_2027")
M_MIN, MIN_RECORDINGS = 20, 2

o = liuice_oof()
rec, df, y = o["rec"], o["df"], o["y"]
fam_out = {f: {k: v for k, v in r.items() if k in ("f0", "f1", "f0_macro_f1", "f1_macro_f1", "disagreement_rate")}
           for f, r in o["families"].items()}
primary = o["primary"]
p0, p1 = o["families"][primary]["p0"], o["families"][primary]["p1"]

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
