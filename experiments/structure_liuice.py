"""Task 2.5: structural isolability of the 4 LiU-ICE faults for every sensor set S∪G,
where S = {y_p_ic, y_p_im, y_W_af} (the faulted sensors) and G is any subset of the rest.

Output: results/structure/liuice_isolability.json
"""
import importlib.util
import itertools
import json
from pathlib import Path

from micore_fuse.provenance import provenance
from micore_fuse.structure import isolability_matrix, isolable_pairs

ROOT = Path(__file__).resolve().parents[1]
PROV = provenance("liuice_model")  # verifies the model files before they are executed
spec = importlib.util.spec_from_file_location("engine_model", ROOT / "data/raw/liuice_model/engine_model.py")
engine_model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(engine_model)
M = engine_model.LiU_ICE_model

S = ("y_p_ic", "y_p_im", "y_W_af")
CANDIDATES = tuple(z for z in M.z if z not in S)
all_pairs = [tuple(p) for p in itertools.combinations(M.f, 2)]

rows = []
for r in range(len(CANDIDATES) + 1):
    for G in itertools.combinations(CANDIDATES, r):
        keep = set(S) | set(G)
        rows.append({
            "G": list(G),
            "isolable": [list(p) for p in isolable_pairs(M, keep)],
            "im": isolability_matrix(M, keep).tolist(),  # im[i][j] = 1: fault i not isolable from j
        })

out = {
    "model": "organisers' engine_model.py (see data/manifests/liuice_model.json)",
    "faults": list(M.f),
    "S": list(S),
    "candidates": list(CANDIDATES),
    "pairs": [list(p) for p in all_pairs],
    "subsets": rows,
    "provenance": PROV,
}
dest = ROOT / "results/structure/liuice_isolability.json"
dest.parent.mkdir(parents=True, exist_ok=True)
dest.write_text(json.dumps(out, indent=1) + "\n")

base = rows[0]["isolable"]
print("S only:", base)
full = rows[-1]["isolable"]
print("all sensors:", full)
from collections import Counter
print(Counter(len(r["isolable"]) for r in rows))
