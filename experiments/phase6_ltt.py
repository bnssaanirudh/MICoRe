"""Phase 6 (task 6.4): Learn-then-Test risk control on synthetic worlds, protocol section 8 and Amendment 9 (D-039).

Per replication: a new world; a run is one class drawn at random with T i.i.d. samples. f0 / f1 are LDA on X_S / X_S∪X_G, cross-fitted
over 5 groups of development runs, then refitted on all development runs. The gate (G2S spec: class and pair effects plus the
statistical block [noisy Delta D, D_S]) is fitted on development events with fixed penalties. A 20-level nested threshold grid is
set from the gate's development scores. 300 calibration runs give LTT p-values (exact binomial for binary run harm, Hoeffding for
run-averaged loss) tested by fixed sequence at delta = 0.10; the certified threshold is checked on 2,000 fresh test runs.
Output: results/phase6/ltt_synthetic.json
"""
import json
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA

from micore_fuse import gates as g
from micore_fuse.baselines import crossfit
from micore_fuse.descriptors import standardise_table
from micore_fuse.ltt import fixed_sequence, p_binomial, p_hoeffding
from micore_fuse.provenance import provenance
from micore_fuse.splits import stream
from micore_fuse.synthetic import DS, descriptor, make_world, pair_table, sample

ROOT = Path(__file__).resolve().parents[1]
KS, D_S, NOISE, D_G = (8, 12, 16), (0.5, 2.0, 8.0), (0.0, 0.5, 1.0), 1.5
REPS, T, N_DEV, N_CAL, N_TEST, GRID = 200, 50, 200, 300, 2000, 20
ALPHAS, DELTA, BETA, LAM = (0.10, 0.05, 0.02), 0.10, 2.0, (1.0, 1.0, 1.0)


def runs(w, n, rng, cover=False):
    y_run = rng.permutation(np.arange(n) % w.K) if cover else rng.integers(w.K, size=n)
    y, rec = np.repeat(y_run, T), np.repeat(np.arange(n), T)
    xs, xg = sample(w, y, rng)
    return np.hstack([xs, xg]), y, rec


def per_run(ev, idx, q, lam, n, offset):
    """Per-run binary harm, run-averaged loss and run-averaged utility for accepting events with score >= lam."""
    a = q >= lam
    rec, o = ev["rec"][idx] - offset, ev["o"][idx]
    flips = np.bincount(rec, a & (o == 2), minlength=n)
    corr = np.bincount(rec, a & (o == 1), minlength=n)
    return flips > 0, flips / T, (corr - BETA * flips) / T, a.mean() if len(a) else 0.0


def one(K, d_s, c, rng):
    w = make_world(rng, K, d_s, D_G)
    t = pair_table(w)
    Xd, yd, rd = runs(w, N_DEV, rng, cover=True)
    split = rd % 5
    P0 = crossfit(LDA, Xd[:, :DS], yd, split)[1]
    P1 = crossfit(LDA, Xd, yd, split)[1]
    m0, m1 = LDA().fit(Xd[:, :DS], yd), LDA().fit(Xd, yd)
    tab = np.zeros((K, K, 2))
    dDn = descriptor(t["dD"], c, rng)
    tab[t["i"], t["j"], 0] = tab[t["j"], t["i"], 0] = dDn
    tab[t["i"], t["j"], 1] = tab[t["j"], t["i"], 1] = t["D_S"]
    dD, dI = standardise_table(np.log1p(tab))[None], np.zeros((K, K, 2))
    Xc, yc, rc = runs(w, N_CAL, rng)
    Xt, yt, rt = runs(w, N_TEST, rng)
    ones = lambda n: np.ones(n)
    parts = [g.make_events(P0, P1, yd, rd, np.zeros(len(yd), int), ones(len(yd)), ones(len(yd)))]
    for X, y, r, off in ((Xc, yc, rc, N_DEV), (Xt, yt, rt, N_DEV + N_CAL)):
        parts.append(g.make_events(m0.predict_proba(X[:, :DS]), m1.predict_proba(X), y, r + off, np.zeros(len(y), int),
                                   ones(len(y)), ones(len(y))))
    ev = {k: np.concatenate([p[k] for p in parts]) for k in parts[0] if k != "K"}
    ev["K"], ev["split"] = K, np.zeros(len(ev["i"]), int)
    n0, n1 = len(parts[0]["i"]), len(parts[1]["i"])
    idx_d, idx_c, idx_t = np.arange(n0), np.arange(n0, n0 + n1), np.arange(n0 + n1, len(ev["i"]))
    q = g.score(g.fit_predict(g.fold_blocks(ev, idx_d, np.r_[idx_d, idx_c, idx_t], dI, dD), g.SPEC["G2S"], LAM), BETA)
    qd, qc, qt = q[:n0], q[n0:n0 + n1], q[n0 + n1:]
    grid = np.quantile(qd, 1 - np.arange(1, GRID + 1) / GRID)  # nested: conservative (few accepts) to permissive
    cal = [per_run(ev, idx_c, qc, lam, N_CAL, N_DEV) for lam in grid]
    out = {}
    for risk in ("run_harm", "run_loss"):
        for alpha in ALPHAS:
            if risk == "run_harm":
                pv = [p_binomial(int(h.sum()), N_CAL, alpha) for h, _, _, _ in cal]
            else:
                pv = [p_hoeffding(float(l.mean()), N_CAL, alpha) for _, l, _, _ in cal]
            m = fixed_sequence(pv, DELTA)
            lam = grid[m] if m >= 0 else np.inf
            h, l, u, rate = per_run(ev, idx_t, qt, lam, N_TEST, N_DEV + N_CAL)
            realised = float(h.mean() if risk == "run_harm" else l.mean())
            out[(risk, alpha)] = (m >= 0, realised > alpha, realised, float(u.mean()), float(rate))
    h, l, u, rate = per_run(ev, idx_t, qt, -np.inf, N_TEST, N_DEV + N_CAL)  # always fuse, for reference
    return out, (float(h.mean()), float(l.mean()), float(u.mean()))


def main():
    root = stream("synthetic").spawn(5)[4]  # amendment 3: one child of `synthetic` per task; children 0-3 are phase 4
    cells = [(K, d_s, c) for K in KS for d_s in D_S for c in NOISE]
    rngs = root.spawn(len(cells))
    jobs = [(cell, r) for cell, rc in zip(cells, rngs) for r in rc.spawn(REPS)]
    res = Parallel(n_jobs=-1, batch_size=8)(delayed(one)(*cell, r) for cell, r in jobs)
    table = []
    for n, cell in enumerate(cells):
        rows = res[n * REPS:(n + 1) * REPS]
        always = np.mean([r[1] for r in rows], axis=0)
        for risk in ("run_harm", "run_loss"):
            for alpha in ALPHAS:
                v = np.array([r[0][(risk, alpha)] for r in rows], dtype=float)
                table.append({"K": cell[0], "d_s": cell[1], "noise": cell[2], "risk": risk, "alpha": alpha,
                              "certified_share": v[:, 0].mean(), "violation_rate": v[:, 1].mean(),
                              "mean_realised_risk": v[:, 2].mean(), "mean_utility": v[:, 3].mean(), "mean_override_rate": v[:, 4].mean(),
                              "always_fuse_run_harm": always[0], "always_fuse_run_loss": always[1], "always_fuse_utility": always[2]})
    worst = max(r["violation_rate"] for r in table)
    out = {"protocol": "docs/protocol.md section 8 + Amendment 9", "provenance": provenance(), "delta": DELTA, "reps_per_cell": REPS,
           "max_violation_rate": worst, "valid_all_cells": bool(worst <= DELTA), "cells": table}
    (ROOT / "results/phase6/ltt_synthetic.json").write_text(json.dumps(out, indent=1) + "\n")
    print("max violation rate", round(worst, 3), "(must be <= delta = 0.10 up to Monte Carlo error)")
    for risk in ("run_harm", "run_loss"):
        for alpha in ALPHAS:
            s = [r for r in table if r["risk"] == risk and r["alpha"] == alpha]
            print(f"{risk:8s} a={alpha:.2f} certified {np.mean([r['certified_share'] for r in s]):.2f} "
                  f"violations {np.mean([r['violation_rate'] for r in s]):.3f} (max {max(r['violation_rate'] for r in s):.3f}) "
                  f"utility {np.mean([r['mean_utility'] for r in s]):+.4f} vs always {np.mean([r['always_fuse_utility'] for r in s]):+.4f}")


if __name__ == "__main__":
    main()
