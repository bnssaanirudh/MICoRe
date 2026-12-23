"""Task 8.1: per-event incumbent/fused/gate export of Chambers DEVELOPMENT data for the workbench. Not a new experiment.

Rebuilds the phase 5 events, refits B3, G1+ and G3 with the penalties and override rate frozen in
results/phase5/development_chambers.json (no tuning), and asserts that the development utilities match that file.
Test recordings are never loaded. Output: results/workbench/chambers_development_events.json
"""
import json
from pathlib import Path

import numpy as np

from micore_fuse import gates as g
from micore_fuse.descriptors import statistical_tables, structural_table_chambers
from micore_fuse.pipeline import chambers_oof
from micore_fuse.provenance import provenance

ROOT = Path(__file__).resolve().parents[1]
BETA = 2.0
PROV = provenance("chambers_lt_interventions_standard_v1", "chambers_ground_truth")
frozen = json.loads((ROOT / "results/phase5/development_chambers.json").read_text())["chambers"]


def reliability(Gx, split):
    """Same label-free rule as experiments/phase5_development.py."""
    rg = np.zeros(len(Gx))
    for s in np.unique(split):
        lo, hi = np.percentile(Gx[split != s], [0.5, 99.5], axis=0)
        m = split == s
        rg[m] = ((Gx[m] >= lo) & (Gx[m] <= hi)).all(1)
    return rg


o = chambers_oof()
df, split = o["df"], o["split"]
fam = o["families"][o["primary"]]
classes = list(fam["classes"])
assert classes == frozen["classes"]
XS, XG = df[o["S"]].to_numpy(), df[o["G"]].to_numpy()
y = np.searchsorted(classes, o["y"])
recs, rec = np.unique(df["recording"].to_numpy(), return_inverse=True)
T = {r: int((rec == r).sum()) for r in range(len(recs))}
ev = g.make_events(fam["P0"], fam["P1"], y, rec, split, np.ones(len(y)), reliability(XG, split))
dI = structural_table_chambers(classes)
dD = statistical_tables(XS, np.hstack([XS, XG]), y, len(classes), split)
audit = json.loads((ROOT / "results/phase3/chambers_audit.json").read_text())
idx = {c: n for n, c in enumerate(classes)}
pf = {tuple(sorted((idx[a], idx[b]))): p["fold"] for p in audit["pairs"] if p["eligible"] for a, b in [p["pair"]]}
ef = np.array([pf.get((min(a, b), max(a, b)), -1) for a, b in zip(ev["i"], ev["j"])])
folds = sorted(set(pf.values()))
tests = [np.flatnonzero(ef == f) for f in folds]
trains = [np.flatnonzero(ef != f) for f in folds]
sel = np.concatenate(tests)
rate = frozen["common_override_rate"]["2"]
phi = ev["phi"][sel]
accept, scores = {"B1": np.ones(len(sel), bool)}, {}
scores["B3"] = phi[:, 3] - BETA * phi[:, 2]
for name in ("G1+", "G3"):
    lam = tuple(frozen["gates"][name]["penalties_class_desc_pair"])
    P = np.vstack([g.fit_predict(g.fold_blocks(ev, tr, te, dI, dD), g.SPEC[name], lam) for tr, te in zip(trains, tests)])
    scores[name] = g.score(P, BETA)
for name in ("B3", "G1+", "G3"):
    accept[name] = g.accept_top(scores[name], rate)
summary = {}
for name, a in accept.items():
    u = float(g.run_utility(ev, sel, a, BETA, T).mean())
    # self-check: the export must reproduce the committed development result
    assert abs(u - frozen["gates"][name]["beta=2"]["utility"]) < 1e-9, (name, u)
    summary[name] = {"utility_beta2": u, "corrections_accepted": int(((ev["o"][sel] == 1) & a).sum()),
                     "flips_accepted": int(((ev["o"][sel] == 2) & a).sum())}

rows = ev["row"][sel]
events = [{"recording": str(recs[ev["rec"][k]]), "timestamp": float(df["timestamp"].iloc[r]),
           "true": classes[ev["y"][k]], "incumbent_f0": classes[ev["i"][k]], "fused_f1": classes[ev["j"][k]],
           "outcome": ("neutral", "correction", "flip")[ev["o"][k]], "pair_fold": int(ef[k]),
           "structural_descriptor": dI[ev["i"][k], ev["j"][k]].tolist(),
           "statistical_descriptor": dD[ev["split"][k], ev["i"][k], ev["j"][k]].tolist(),
           "score": {n: float(s[m]) for n, s in scores.items()},
           "accept": {n: bool(a[m]) for n, a in accept.items()}}
          for m, (k, r) in enumerate(zip(sel, rows))]
out = {"description": __doc__.splitlines()[0], "beta": BETA, "common_override_rate": rate, "classes": classes,
       "events": len(events), "summary": summary, "rows": events, "provenance": PROV}
dest = ROOT / "results/workbench/chambers_development_events.json"
dest.parent.mkdir(parents=True, exist_ok=True)
dest.write_text(json.dumps(out, indent=1) + "\n")
print(f"{len(events)} events; " + ", ".join(f"{n} U={v['utility_beta2']:.5f}" for n, v in summary.items()))
