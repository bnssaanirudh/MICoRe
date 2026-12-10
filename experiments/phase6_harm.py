"""Phase 6: empirical negative-flip harm on the Causal Chambers test recordings (D-010: physical data get no certificate).

Held-out-pair gates exactly as phase6_heldout.py (frozen penalties and r*, beta = 2). Per test recording: negative-flip rate
(flips / windows) and whether any flip occurred. The share of recordings with a flip gets an exact Clopper-Pearson 95% interval.
Descriptive only; no hypothesis test. Output: results/phase6/harm_chambers.json
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta as beta_dist

from micore_fuse import gates as g
from micore_fuse.provenance import provenance
from phase6_heldout import heldout_predict
from phase6_test import COMPARATOR, LAM, PRIMARY_BETA, RATE, build

ROOT = Path(__file__).resolve().parents[1]


def clopper_pearson(k, n):
    lo = 0.0 if k == 0 else float(beta_dist.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(0.975, k + 1, n - k))
    return [lo, hi]


def main():
    st = build()
    ev, sel, T, K = st["ev"], st["sel"], st["T"], len(st["classes"])
    key = np.minimum(ev["i"][sel], ev["j"][sel]) * K + np.maximum(ev["i"][sel], ev["j"][sel])
    test_fold = np.array([st["pf"][(k // K, k % K)] for k in key])
    phi, rate = ev["phi"][sel], RATE[PRIMARY_BETA]
    accept = {"B1 (always fuse)": np.ones(len(sel), bool),
              "B3": g.accept_top(phi[:, 3] - PRIMARY_BETA * phi[:, 2], rate)}
    for name in (COMPARATOR, "G3"):
        accept[name] = g.accept_top(g.score(heldout_predict(st, test_fold, g.SPEC[name], LAM[name]), PRIMARY_BETA), rate)
    recs, flip = ev["rec"][sel], ev["o"][sel] == 2
    out = {}
    for name, a in accept.items():
        flips = np.array([(a & flip & (recs == r)).sum() for r in sorted(T)])
        rate_r = flips / np.array([T[r] for r in sorted(T)])
        k, n = int((flips > 0).sum()), len(flips)
        out[name] = {"mean_flip_rate": float(rate_r.mean()), "max_flip_rate": float(rate_r.max()),
                     "recordings_with_a_flip": k, "recordings": n, "share_ci95_clopper_pearson": clopper_pearson(k, n),
                     "per_recording_flip_rate": rate_r.tolist()}
        print(f"{name:18s} mean flip rate {rate_r.mean():.4f} (max {rate_r.max():.4f}); recordings with a flip {k}/{n} "
              f"CI {clopper_pearson(k, n)}")
    res = {"protocol": "docs/protocol.md + D-010 (empirical physical harm) + D-042", "provenance":
           provenance("chambers_lt_interventions_standard_v1", "chambers_ground_truth"), "beta": PRIMARY_BETA, "harm": out}
    (ROOT / "results/phase6/harm_chambers.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    assert clopper_pearson(0, 20)[1] < 0.17 < clopper_pearson(1, 20)[1]  # 0/20: upper bound 0.168
    main()
