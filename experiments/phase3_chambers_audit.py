"""Tasks 3.2-3.3, Chambers: matched f0/f1 baselines and the disagreement-support audit on DEVELOPMENT recordings only.

Test recordings are never loaded (docs/protocol.md section 9, gate A item 1).
Output: results/phase3/chambers_audit.json
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from micore_fuse.pipeline import chambers_oof
from micore_fuse.provenance import provenance
from micore_fuse.splits import pair_folds

ROOT = Path(__file__).resolve().parents[1]
PROV = provenance("chambers_lt_interventions_standard_v1", "chambers_ground_truth")
M_MIN, MIN_RECORDINGS, GATE_B_MIN_PAIRS = 20, 2, 30  # protocol section 0

o = chambers_oof()
df, y, blocks, dev = o["df"], o["y"], o["split"], o["dev"]
fam_out = {f: {k: v for k, v in r.items() if k in ("f0", "f1", "f0_macro_f1", "f1_macro_f1", "disagreement_rate")}
           for f, r in o["families"].items()}
oof = {f: (r["p0"], r["p1"]) for f, r in o["families"].items()}
primary = o["primary"]  # protocol: higher mean dev macro-F1 of f1

def audit(p0, p1):
    pairs = defaultdict(lambda: {"events": 0, "recordings": set(), "corrections": 0, "flips": 0, "neutral": 0})
    for k in np.flatnonzero(p0 != p1):
        i, j, t = p0[k], p1[k], y[k]
        d = pairs[tuple(sorted((i, j)))]
        d["events"] += 1
        d["recordings"].add(df["recording"].iat[k])
        d["corrections" if j == t else "flips" if i == t else "neutral"] += 1
    return pairs

pairs = audit(*oof[primary])
eligible = sorted(p for p, d in pairs.items() if d["events"] >= M_MIN and len(d["recordings"]) >= MIN_RECORDINGS)

sig = json.loads((ROOT / "results/structure/chambers_signatures.json").read_text())["pairs"]
status = {tuple(r["pair"]): "gained" if r["gained"] else "never" if not r["I_SG"] else "other" for r in sig}
folds = pair_folds({p: status[p] for p in eligible})

def recall(pred):
    return {c: float((pred[y == c] == c).mean()) for c in sorted(set(y))}

out = {
    "protocol": "docs/protocol.md (tag protocol-v1)",
    "per_target_recall": {"f0": recall(oof[primary][0]), "f1": recall(oof[primary][1])},
    "recordings_used": {"development": len(dev), "test": 0},
    "families": fam_out,
    "primary_family": primary,
    "events": int((oof[primary][0] != oof[primary][1]).sum()),
    "rows": int(len(y)),
    "candidate_pairs_with_events": len(pairs),
    "eligible_pairs": len(eligible),
    "gate_B_min_pairs": GATE_B_MIN_PAIRS,
    "gate_B_passed": len(eligible) >= GATE_B_MIN_PAIRS,
    "eligible_by_structure": {s: sum(status[p] == s for p in eligible) for s in ("gained", "other", "never")},
    "pairs": [
        {"pair": list(p), "events": d["events"], "recordings": len(d["recordings"]), "corrections": d["corrections"],
         "flips": d["flips"], "neutral": d["neutral"], "eligible": p in folds, "structure": status[p], "fold": folds.get(p)}
        for p, d in sorted(pairs.items())
    ],
    "provenance": PROV,
}
dest = ROOT / "results/phase3/chambers_audit.json"
dest.parent.mkdir(parents=True, exist_ok=True)
dest.write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps({k: v for k, v in out.items() if k not in ("pairs", "provenance")}, indent=1))
