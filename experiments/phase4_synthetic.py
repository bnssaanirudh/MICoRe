"""Phase 4 (tasks 4.1-4.3): analytical checks and synthetic worlds (docs/protocol.md section 8).

4.1 Monte Carlo against the Gaussian closed forms (incremental KL, KL, Bayes error on S and on S∪G).
4.2 Shrinkage risk R(n) against simulation, 200 replications per cell.
4.3 Properties of the synthetic world generator over K in {8, 12, 16}, baseline separation and descriptor noise.
No physical data are read. Output: results/phase4/synthetic.json
"""
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np

from micore_fuse.provenance import provenance
from micore_fuse.splits import stream
from micore_fuse.synthetic import (bayes_error, descriptor, identity_check, make_world, pair_table, shrinkage_risk,
                                   simulate_shrinkage)

ROOT = Path(__file__).resolve().parents[1]
KS, D_S, NOISE, N_W = (8, 12, 16), (0.5, 2.0, 8.0), (0.0, 0.5, 1.0), (5, 10, 20, 40)
REPS = 200
rng41, rng42, rng43, rng_cal = stream("synthetic").spawn(4)
z_crit = lambda m: NormalDist().inv_cdf(1 - 0.01 / (2 * m))  # Bonferroni, 1% family-wise, two-sided

# 4.1 -------------------------------------------------------------------------------------------
checks = []
for K in KS:
    for d_s in D_S:
        w = make_world(rng41, K, d_s=d_s, d_g=1.5)
        t = pair_table(w)
        pairs = [(0, 1)] + [tuple(rng41.choice(K, 2, replace=False)) for _ in range(9)]  # (0, 1) is the null pair
        for i, j in pairs:
            for name, (a, mc, se) in identity_check(w, int(i), int(j), 200_000, rng41).items():
                checks.append({"K": K, "d_s": d_s, "pair": [int(i), int(j)], "quantity": name,
                               "analytic": a, "mc": mc, "se": se, "z": (mc - a) / se if se > 1e-9 else 0.0})
z = np.array([c["z"] for c in checks])
# calibration: a fresh world and pair per draw. If the closed forms are right, z is N(0, 1) (the checks above share samples
# within a pair, so their z are correlated; this removes that dependence)
cal = {q: [] for q in ("dD", "D_full", "bayes_full", "bayes_S")}
for _ in range(400):
    K = int(rng_cal.choice(KS))
    w = make_world(rng_cal, K, float(rng_cal.choice(D_S)), 1.5)
    i, j = rng_cal.choice(K, 2, replace=False)
    for q, (a, mc, se) in identity_check(w, int(i), int(j), 50_000, rng_cal).items():
        if se > 1e-9:
            cal[q].append((mc - a) / se)
r_cal = {q: {"n": len(v), "mean": float(np.mean(v)), "sd": float(np.std(v)), "max_abs": float(np.abs(v).max())} for q, v in cal.items()}
r41 = {"n_checks": len(checks), "max_abs_z": float(np.abs(z).max()), "bonferroni_limit": z_crit(len(checks)),
       "n_abs_z_gt_3": int((np.abs(z) > 3).sum()), "calibration": r_cal,
       "passed": bool(np.abs(z).max() < z_crit(len(checks)) and all(0.9 < c["sd"] < 1.1 for c in r_cal.values())), "checks": checks}

# 4.2 -------------------------------------------------------------------------------------------
cells = []
for r2 in (0.0, 0.25, 0.5, 0.75):
    for n in (0, 1, 2, 5, 10, 20, 50, 100):
        a, b = simulate_shrinkage(rng42, n, 1.0, 1.0, r2, REPS)
        f_d, f_0 = shrinkage_risk(n, 1.0, 1.0 - r2), shrinkage_risk(n, 1.0, 1.0)
        se = lambda x: float(x.std(ddof=1) / np.sqrt(len(x)))
        cells.append({"r2": r2, "n": n, "risk_d": [f_d, float(a.mean()), se(a)], "risk_0": [f_0, float(b.mean()), se(b)],
                      "gap": [f_0 - f_d, float((b - a).mean()), se(b - a)],
                      "z": [float((a.mean() - f_d) / se(a)), float((b.mean() - f_0) / se(b))]})
gaps = lambda r2: [c["gap"][0] for c in cells if c["r2"] == r2]
z42 = np.abs([v for c in cells for v in c["z"]])
r42 = {"reps": REPS, "pairs_per_rep": 100, "max_abs_z": float(z42.max()),
       "gap_zero_without_descriptor": bool(np.allclose(gaps(0.0), 0)),
       "gap_decreases_in_n": all(np.all(np.diff(gaps(r)) <= 1e-12) for r in (0.25, 0.5, 0.75)),
       "gap_increases_in_r2": bool(all(np.all(np.diff([gaps(r)[k] for r in (0.0, 0.25, 0.5, 0.75)]) > 0) for k in range(8))),
       "bonferroni_limit": z_crit(2 * len(cells)),
       "passed": bool(z42.max() < z_crit(2 * len(cells))), "cells": cells}

# 4.3 -------------------------------------------------------------------------------------------
grid = []
for K in KS:
    for d_s in D_S:
        rows = []
        for _ in range(REPS):
            w = make_world(rng43, K, d_s=d_s, d_g=1.5)
            t = pair_table(w)
            pos = t["dD"][t["dD"] > 1e-12]
            rows.append({"mean_D_S": t["D_S"].mean(), "mean_dD": t["dD"].mean(), "n_null": int((t["dD"] < 1e-12).sum()),
                         "spread": float(np.quantile(pos, 0.9) / np.quantile(pos, 0.1)),
                         "err_S": float(np.mean([bayes_error(d) for d in t["D_S"]])),
                         "err_full": float(np.mean([bayes_error(d) for d in t["D_full"]])),
                         "corr": {str(c): float(np.corrcoef(descriptor(t["dD"], c, rng43), t["dD"])[0, 1]) for c in NOISE}})
        grid.append({"K": K, "d_s": d_s, "pairs": K * (K - 1) // 2,
                     "max_dev_mean_D_S": max(abs(r["mean_D_S"] - d_s) for r in rows),
                     "max_dev_mean_dD": max(abs(r["mean_dD"] - 1.5) for r in rows),
                     "null_pairs": sorted({r["n_null"] for r in rows}),
                     "median_spread_q90_q10": float(np.median([r["spread"] for r in rows])),
                     "mean_bayes_error_S": float(np.mean([r["err_S"] for r in rows])),
                     "mean_bayes_error_SG": float(np.mean([r["err_full"] for r in rows])),
                     "mean_descriptor_corr": {str(c): float(np.mean([r["corr"][str(c)] for r in rows])) for c in NOISE}})
r43 = {"worlds_per_cell": REPS, "noise_levels_in_sd_of_dD": list(NOISE), "training_worlds_grid": list(N_W), "cells": grid,
       "passed": bool(all(g["max_dev_mean_D_S"] < 1e-9 and g["max_dev_mean_dD"] < 1e-9 and g["null_pairs"] == [1] for g in grid))}

out = ROOT / "results/phase4/synthetic.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"provenance": provenance(), "4.1_identities": r41, "4.2_shrinkage": r42, "4.3_worlds": r43}, indent=1) + "\n")
print(f"4.1 max|z|={r41['max_abs_z']:.2f} (limit {r41['bonferroni_limit']:.2f}) over {r41['n_checks']} checks; calibration sd {[round(c['sd'], 2) for c in r_cal.values()]}, passed={r41['passed']}")
print(f"4.2 max|z|={r42['max_abs_z']:.2f}, gap0={r42['gap_zero_without_descriptor']} dec_n={r42['gap_decreases_in_n']} inc_r2={r42['gap_increases_in_r2']}, passed={r42['passed']}")
for g in grid:
    print(f"4.3 K={g['K']:2d} d_s={g['d_s']:>4} spread={g['median_spread_q90_q10']:6.1f} err S={g['mean_bayes_error_S']:.3f} SG={g['mean_bayes_error_SG']:.3f} corr={g['mean_descriptor_corr']}")
print("4.3 passed =", r43["passed"])
