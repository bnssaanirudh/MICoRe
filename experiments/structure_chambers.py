"""Task 2.6: graph-reachability signatures of the Causal Chambers light-tunnel targets
within S = {ir_1..3, vis_1..3} and S∪G (G = {angle_1, angle_2, current}).

Two targets are structurally isolable on a sensor set when they reach different
sets of those sensors (proposal V8.2, section 6.3; an empty set counts as a signature).
Output: results/structure/chambers_signatures.json
"""
import itertools
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from micore_fuse.leakage import G, S
from micore_fuse.provenance import provenance

ROOT = Path(__file__).resolve().parents[1]
PROV = provenance("chambers_ground_truth", "chambers_lt_interventions_standard_v1")
adj = pd.read_csv(ROOT / "data/raw/chambers_ground_truth/adjacency_lt_standard.csv", index_col=0)
assert list(adj.index) == list(adj.columns)

# Targets = intervened variables observed at two or more strengths in the dataset.
names = [p.stem.removeprefix("uniform_") for p in (ROOT / "data/raw/chambers_lt_interventions_standard_v1").rglob("uniform_*.csv")]
strengths = Counter(n.rsplit("_", 1)[0] for n in names if n != "reference")
targets = sorted(t for t, k in strengths.items() if k >= 2)
assert len(targets) == 20, targets


def reach(node):
    seen, todo = set(), [node]
    while todo:
        for child in adj.columns[adj.loc[todo.pop()] == 1]:
            if child not in seen:
                seen.add(child)
                todo.append(child)
    return seen


sig = {t: {"S": sorted(reach(t) & set(S)), "SG": sorted(reach(t) & set(S + G))} for t in targets}


def isolable(a, b, key):
    return sig[a][key] != sig[b][key]


pairs = []
for a, b in itertools.combinations(targets, 2):
    i_s, i_sg = isolable(a, b, "S"), isolable(a, b, "SG")
    pairs.append({"pair": [a, b], "I_S": i_s, "I_SG": i_sg, "gained": i_sg and not i_s})

# Self-check against the claims in proposal V8.2, section 9.1.
P = {tuple(p["pair"]): p for p in pairs}
assert P[("pol_1", "pol_2")]["gained"] and P[("osr_angle_1", "osr_angle_2")]["gained"]
assert not P[("diode_ir_1", "t_ir_1")]["I_SG"] and not P[("osr_c", "v_c")]["I_SG"]
assert not P[("osr_angle_1", "v_angle_1")]["I_SG"]
assert sig["red"]["S"] == sig["green"]["S"] == sig["blue"]["S"]

summary = {
    "undetectable_on_S": [t for t in targets if not sig[t]["S"]],
    "pairs": len(pairs),
    "isolable_S": sum(p["I_S"] for p in pairs),
    "isolable_SG": sum(p["I_SG"] for p in pairs),
    "gained": sum(p["gained"] for p in pairs),
    "lost": sum(p["I_S"] and not p["I_SG"] for p in pairs),
    "never": sum(not p["I_SG"] for p in pairs),
}
out = {"graph": "adjacency_lt_standard.csv (see data/manifests/chambers_ground_truth.json)",
       "S": S, "G": G, "signatures": sig, "summary": summary, "pairs": pairs, "provenance": PROV}
dest = ROOT / "results/structure/chambers_signatures.json"
dest.parent.mkdir(parents=True, exist_ok=True)
dest.write_text(json.dumps(out, indent=1) + "\n")
print(summary)
for t in targets:
    print(f"{t:12s} S={sig[t]['S']}  SG={sig[t]['SG']}")
print("never isolable:", [p["pair"] for p in pairs if not p["I_SG"]])
