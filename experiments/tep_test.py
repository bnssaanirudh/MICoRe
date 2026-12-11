"""TEP step 2: calibration and test (docs/protocol.md Amendment 10, D-043), with the frozen development values of
results/tep/development.json. Opens the testing files once: simulationRun 101-200 of every class = calibration (1,800 runs),
1-100 = test (1,800 runs).

f0 / f1: the development choice (family and hyperparameters) refitted on all development runs. Development events are
re-created by cross-fitting the same models over the same run folds (checked against the committed event count). Every
calibration and test event is scored by the gate fitted on development events without its pair's fold (held-out-pair
estimand); events of pairs that are not eligible are never overridden. One statistical descriptor table and one G reliability
range are fitted on all development windows (as Amendment 8).

T1: mean over test runs of U(G2) - U(G1+), beta = 2, at the frozen override rate r*; per-run utility over all windows of the run;
pairs below the evaluation floor (10 test events from 2 runs) are not overridden. Supported if the 95% run-clustered bootstrap
interval excludes 0 and the development MDE is at most 0.02.
T2 (Holm, family of two): G2 - G2piD (25 permutations of the statistical block within support strata, each retuned on the
development pair folds on the full grid, then scored on test like G2) and G2 - B3.
Learn-then-Test for G1+ and G2: nested grid = 20 upper quantiles of the gate's held-out development scores; run harm (any accepted
negative flip; exact binomial) and run loss (accepted flips / windows; Hoeffding) on the calibration runs; fixed sequence at
delta = 0.10 for alpha in {0.10, 0.05, 0.02}; the certified threshold is applied to the test runs (realised run harm with a
Clopper-Pearson interval, run loss and utility). Output: results/tep/test.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from micore_fuse import gates as g
from micore_fuse import ltt
from micore_fuse.baselines import FAMILIES_SCALED, crossfit
from micore_fuse.data import tep
from micore_fuse.data.liuice import feature_names
from micore_fuse.descriptors import kl_tables, standardise_table, statistical_tables
from micore_fuse.pipeline import DEV_RUNS, tep_folds
from micore_fuse.provenance import provenance
from micore_fuse.splits import stream
from micore_fuse.stats import cluster_boot, holm, two_sided_p
from phase6_harm import clopper_pearson

ROOT = Path(__file__).resolve().parents[1]
DEV = json.loads((ROOT / "results/tep/development.json").read_text())
BETA, RATE, PERMS, FLOOR = 2.0, DEV["common_override_rate"]["2"], 25, (10, 2)
LAM = {n: tuple(DEV["gates"][n]["penalties_class_desc_pair"]) for n in ("G1+", "G2")}
ALPHAS, DELTA, FULL = (0.10, 0.05, 0.02), 0.10, [(a, b, c) for a in g.GRID for b in g.GRID for c in g.GRID]
CAL_RUNS, TEST_RUNS = range(101, 201), range(1, 101)
S, SG, GF = feature_names(tep.S), feature_names(tep.S + tep.G), feature_names(tep.G)


def weights(df):
    n = df.groupby("run")["run"].transform("size").to_numpy()
    return (1 / n) / (1 / n).mean()


def predict(m0, m1, runs, lo, hi, classes):
    """Load one block of testing runs, keep only what the gates need (the window features are dropped)."""
    d = tep.load("testing", runs)
    rg = ((d[GF].to_numpy() >= lo) & (d[GF].to_numpy() <= hi)).all(1)
    out = {"P0": m0.predict_proba(d[S].to_numpy()), "P1": m1.predict_proba(d[SG].to_numpy()), "rg": rg,
           "y": np.searchsorted(classes, d["class"].to_numpy()), "run": d["run"].to_numpy(), "w": weights(d)}
    return out


def main():
    prov = provenance("tep_rieth2017")
    classes = np.array(DEV["classes"])
    K, idx = len(classes), {c: n for n, c in enumerate(DEV["classes"])}
    pf = {(min(idx[a], idx[b]), max(idx[a], idx[b])): f for a, b, f in DEV["pair_folds"]}
    nf = len(set(pf.values()))
    # development: same models, same folds, same events as results/tep/development.json
    df = tep.load("training", DEV_RUNS)
    split = df["run"].map(tep_folds(sorted(df["run"].unique()))).to_numpy()
    y, w = np.searchsorted(classes, df["class"].to_numpy()), weights(df)
    make = dict(FAMILIES_SCALED[DEV["primary_family"]])
    XS, XSG = df[S].to_numpy(), df[SG].to_numpy()
    c0, P0 = crossfit(make[DEV["f0"]], XS, y, split, w)
    c1, P1 = crossfit(make[DEV["f1"]], XSG, y, split, w)
    assert (c0 == np.arange(K)).all() and (c1 == np.arange(K)).all()
    Gx = df[GF].to_numpy()
    rg_dev = np.zeros(len(Gx))
    for s in np.unique(split):  # label-free reliability flag, as in the development run
        lo_s, hi_s = np.percentile(Gx[split != s], [0.5, 99.5], axis=0)
        rg_dev[split == s] = ((Gx[split == s] >= lo_s) & (Gx[split == s] <= hi_s)).all(1)
    runs_dev, rec_dev = np.unique(df["run"].to_numpy(), return_inverse=True)
    ev_dev = g.make_events(P0, P1, y, rec_dev, split, w, rg_dev)
    assert len(ev_dev["i"]) == DEV["events"], (len(ev_dev["i"]), DEV["events"])
    dD_split = statistical_tables(XS, XSG, y, K, split)
    dD_all = standardise_table(np.log1p(kl_tables(XS, XSG, y, K, np.ones(len(y), bool))))[None]
    dI = np.zeros((K, K, 2))
    m0 = make[DEV["f0"]]().fit(XS, y, sample_weight=w)
    m1 = make[DEV["f1"]]().fit(XSG, y, sample_weight=w)
    lo, hi = np.percentile(Gx, [0.5, 99.5], axis=0)
    del df, XS, XSG, Gx
    ef_dev = np.array([pf.get((min(a, b), max(a, b)), -1) for a, b in zip(ev_dev["i"], ev_dev["j"])])
    dev_tests = [np.flatnonzero(ef_dev == f) for f in range(nf)]
    dev_trains = [np.flatnonzero(ef_dev != f) for f in range(nf)]

    def dev_scores(spec, lam, donor=None):
        """Held-out development probabilities (pair fold out), pooled over folds in fold order."""
        return np.vstack([g.fit_predict(g.fold_blocks(ev_dev, tr, te, dI, dD_split, None, donor), spec, lam)
                          for tr, te in zip(dev_trains, dev_tests)])

    def score_block(blk, n_rec0):
        """Events of a calibration or test block, scored by every gate with its pair fold held out."""
        ev_b = g.make_events(blk["P0"], blk["P1"], blk["y"], blk["rec"] + n_rec0, np.zeros(len(blk["y"]), int), blk["w"], blk["rg"])
        ev = {k: np.concatenate([ev_dev[k], ev_b[k]]) for k in ev_dev if k != "K"}
        ev["K"], ev["split"] = K, np.zeros(len(ev["i"]), int)
        n_ev = len(ev_dev["i"])
        fold = np.array([pf.get((min(a, b), max(a, b)), -1) for a, b in zip(ev["i"], ev["j"])])
        sel = n_ev + np.flatnonzero(fold[n_ev:] >= 0)

        def P_of(spec, lam, donor=None):
            P = np.zeros((len(sel), 3))
            for f in range(nf):
                m = fold[sel] == f
                if m.any():
                    P[m] = g.fit_predict(g.fold_blocks(ev, np.flatnonzero(fold[:n_ev] != f), sel[m], dI, dD_all, None, donor),
                                         spec, lam)
            return P
        T = {int(r) + n_rec0: int((blk["rec"] == r).sum()) for r in range(blk["rec"].max() + 1)}
        return ev, sel, T, P_of

    def block(runs, n_rec0):
        b = predict(m0, m1, runs, lo, hi, classes)
        names, b["rec"] = np.unique(b["run"], return_inverse=True)
        b["names"] = names
        return b

    out = {"protocol": "docs/protocol.md Amendment 10 (D-043)", "provenance": prov, "beta": BETA, "rate": RATE, "penalties": LAM}
    # ---------------- test: T1, T2 ----------------
    tb = block(TEST_RUNS, len(runs_dev))
    ev, sel, T, P_of = score_block(tb, len(runs_dev))
    key = ev["key"][sel]
    ok = np.zeros(len(sel), bool)  # evaluation floor
    for k in np.unique(key):
        m = key == k
        ok[m] = m.sum() >= FLOOR[0] and len(np.unique(ev["rec"][sel][m])) >= FLOOR[1]
    phi = ev["phi"][sel]

    def top(s):  # r* applies to the events above the floor; the rest are never overridden
        a = np.zeros(len(sel), bool)
        a[ok] = g.accept_top(s[ok], RATE)
        return a
    acc = {"B0": np.zeros(len(sel), bool), "B1": ok.copy(), "Oracle": ok & (ev["o"][sel] == 1), "B3": top(phi[:, 3] - BETA * phi[:, 2])}
    Ptest = {n: P_of(g.SPEC[n], LAM[n]) for n in LAM}
    for n, P in Ptest.items():
        acc[n] = top(g.score(P, BETA))
    U = {n: g.run_utility(ev, sel, a, BETA, T) for n, a in acc.items()}
    strat = np.array([idx[int(r.split(":")[0])] for r in tb["names"]])
    rng = stream("bootstrap")

    def ci(d):
        dist = cluster_boot(d, strat, rng)
        return {"mean": float(d.mean()), "ci95": [float(np.percentile(dist, 2.5)), float(np.percentile(dist, 97.5))],
                "p_bootstrap_two_sided": two_sided_p(dist)}
    d1 = U["G2"] - U["G1+"]
    t1 = ci(d1)
    t1["supported"] = bool((t1["ci95"][0] > 0 or t1["ci95"][1] < 0) and DEV["T1_development"]["mde_R1800"] <= 0.02)
    # placebo G2piD: permute the statistical block within support strata, retune on development pair folds, score test
    a_i, b_i = np.divmod(np.arange(K * K), K)
    n_pair = np.bincount(ev_dev["key"], minlength=K * K)[np.minimum(a_i, b_i) * K + np.maximum(a_i, b_i)]
    pid = ev_dev["i"] * K + ev_dev["j"]
    cnt = np.bincount(pid, minlength=K * K)
    rg_pair = np.where(cnt > 0, np.bincount(pid, weights=ev_dev["phi"][:, 7], minlength=K * K) / np.maximum(cnt, 1), 1.0) >= 0.5
    strat_pairs, prng = g.pair_strata(n_pair, rg_pair, K), stream("placebo")
    Upl, lam_pl = [], []
    for _ in range(PERMS):
        donor = g.permute_within(strat_pairs, prng)
        fbs = [g.fold_blocks(ev_dev, tr, te, dI, dD_split, None, donor) for tr, te in zip(dev_trains, dev_tests)]
        lam = g.tune(fbs, ev_dev, dev_tests, g.SPEC["G2"], FULL, jobs=1)[0]
        a = top(g.score(P_of(g.SPEC["G2"], lam, donor), BETA))
        Upl.append(g.run_utility(ev, sel, a, BETA, T))
        lam_pl.append(list(lam))
    Upl = np.array(Upl)
    t2 = {"G2-G2piD": ci(U["G2"] - Upl.mean(0)), "G2-B3": ci(U["G2"] - U["B3"])}
    for n, p in zip(t2, holm([v["p_bootstrap_two_sided"] for v in t2.values()])):
        t2[n]["p_holm"] = float(p)
    o_sel = ev["o"][sel]
    out["test"] = {"runs": len(tb["names"]), "windows": int(sum(T.values())), "events": int(len(ev["i"]) - len(ev_dev["i"])),
                   "events_scored": int(len(sel)), "events_above_floor": int(ok.sum()),
                   "f0_accuracy": float((tb["P0"].argmax(1) == tb["y"]).mean()), "f1_accuracy": float((tb["P1"].argmax(1) == tb["y"]).mean()),
                   "gates": {n: {"utility": float(U[n].mean()), "override_rate": float(a.mean()) if len(a) else 0.0,
                                 "corrections_accepted": int((a & (o_sel == 1)).sum()), "flips_accepted": int((a & (o_sel == 2)).sum()),
                                 "runs_with_a_flip": int(sum(((a & (o_sel == 2)) & (ev["rec"][sel] == r)).any() for r in T))}
                             for n, a in acc.items()},
                   "T1_G2_minus_G1plus": t1, "T2": t2,
                   "placebo": {"permutations": PERMS, "utility_mean": float(Upl.mean()), "penalties": lam_pl},
                   "per_run_utility": {n: u.tolist() for n, u in U.items()}}
    # ---------------- Learn-then-Test ----------------
    cb = block(CAL_RUNS, len(runs_dev) + len(tb["names"]))
    evc, selc, Tc, Pc_of = score_block(cb, len(runs_dev) + len(tb["names"]))
    del cb
    ltt_out = {}
    for n in LAM:
        s_dev = g.score(dev_scores(g.SPEC[n], LAM[n]), BETA)
        thr = [float(np.quantile(s_dev, 1 - k / 20)) for k in range(1, 20)] + [-np.inf]  # conservative -> permissive
        assert all(a >= b for a, b in zip(thr, thr[1:]))
        sc, st_ = g.score(Pc_of(g.SPEC[n], LAM[n]), BETA), g.score(Ptest[n], BETA)

        def run_stats(scores, ev_, sel_, T_, t):
            a = scores >= t
            flip = a & (ev_["o"][sel_] == 2)
            recs = sorted(T_)
            harm = np.array([flip[ev_["rec"][sel_] == r].any() for r in recs])
            loss = np.array([flip[ev_["rec"][sel_] == r].sum() / T_[r] for r in recs])
            util = g.run_utility(ev_, sel_, a, BETA, T_)
            return harm, loss, util
        cal = [run_stats(sc, evc, selc, Tc, t) for t in thr]
        n_cal = len(Tc)
        res = {"thresholds_share_accepted": [k / 20 for k in range(1, 21)],
               "calibration_runs_with_harm": [int(h.sum()) for h, _, _ in cal],
               "calibration_mean_loss": [float(l.mean()) for _, l, _ in cal]}
        for alpha in ALPHAS:
            for kind in ("harm", "loss"):
                p = [ltt.p_binomial(int(h.sum()), n_cal, alpha) if kind == "harm" else ltt.p_hoeffding(float(l.mean()), n_cal, alpha)
                     for h, l, _ in cal]
                m = ltt.fixed_sequence(p, DELTA)
                if m < 0:
                    res[f"alpha={alpha:g}/{kind}"] = {"certified": False, "share_accepted": 0.0}
                    continue
                h, l, u = run_stats(st_, ev, sel, T, thr[m])
                k_h = int(h.sum())
                res[f"alpha={alpha:g}/{kind}"] = {"certified": True, "share_accepted": (m + 1) / 20,
                                                  "test_runs_with_harm": k_h, "test_runs": len(h),
                                                  "test_harm_share_ci95": clopper_pearson(k_h, len(h)),
                                                  "test_mean_loss": float(l.mean()), "test_utility": float(u.mean())}
        ltt_out[n] = res
    out["ltt"] = {"calibration_runs": len(Tc), "delta": DELTA, "gates": ltt_out}
    dest = ROOT / "results/tep/test.json"
    dest.write_text(json.dumps(out, indent=1) + "\n")
    t = out["test"]
    print(f"test: {t['runs']} runs, {t['events']} events, {t['events_scored']} scored, {t['events_above_floor']} above floor; "
          f"acc f0 {t['f0_accuracy']:.3f} f1 {t['f1_accuracy']:.3f}")
    for n, v in t["gates"].items():
        print(f"  {n:7s} U {v['utility']:+.5f} corr {v['corrections_accepted']} flips {v['flips_accepted']} runs with flip {v['runs_with_a_flip']}")
    print("T1", t1, "\nT2", t2)
    for n, r in ltt_out.items():
        print(n, {k: v for k, v in r.items() if k.startswith("alpha")})


if __name__ == "__main__":
    assert clopper_pearson(0, 1800)[1] < 0.003
    main()
