"""TEP risk certificate with seeds as the independent unit (docs/protocol.md Amendment 11, D-051).

Rebuilds exactly the Amendment 10 scores of experiments/tep_test.py (same development models, events, penalties, pair folds,
threshold grid; nothing retuned), then replaces the run-level exact-binomial certificate by a seed-level one: per seed, the
share of its 18 class runs with an accepted negative flip; Hoeffding-Bentkus p-values over the 100 calibration seeds; fixed
sequence at delta = 0.10. Test: mean over the 100 test seeds with a seed-bootstrap interval. Self-check against
results/tep/test.json. Output: results/tep/seed_ltt.json
"""
import json

import numpy as np

from micore_fuse import gates as g
from micore_fuse import ltt
from micore_fuse.baselines import FAMILIES_SCALED, crossfit
from micore_fuse.data import tep
from micore_fuse.descriptors import kl_tables, standardise_table
from micore_fuse.pipeline import DEV_RUNS, tep_folds
from micore_fuse.provenance import provenance
from micore_fuse.splits import stream
from tep_test import ALPHAS, BETA, CAL_RUNS, DELTA, DEV, GF, LAM, ROOT, SG, TEST_RUNS, S, predict, weights

D044 = json.loads((ROOT / "results/tep/test.json").read_text())["ltt"]["gates"]


def main():
    prov = provenance("tep_rieth2017")
    classes = np.array(DEV["classes"])
    K, idx = len(classes), {c: n for n, c in enumerate(DEV["classes"])}
    pf = {(min(idx[a], idx[b]), max(idx[a], idx[b])): f for a, b, f in DEV["pair_folds"]}
    nf = len(set(pf.values()))
    df = tep.load("training", DEV_RUNS)
    split = df["run"].map(tep_folds(sorted(df["run"].unique()))).to_numpy()
    y, w = np.searchsorted(classes, df["class"].to_numpy()), weights(df)
    make = dict(FAMILIES_SCALED[DEV["primary_family"]])
    XS, XSG = df[S].to_numpy(), df[SG].to_numpy()
    _, P0 = crossfit(make[DEV["f0"]], XS, y, split, w)
    _, P1 = crossfit(make[DEV["f1"]], XSG, y, split, w)
    Gx = df[GF].to_numpy()
    rg_dev = np.zeros(len(Gx))
    for s in np.unique(split):
        lo_s, hi_s = np.percentile(Gx[split != s], [0.5, 99.5], axis=0)
        rg_dev[split == s] = ((Gx[split == s] >= lo_s) & (Gx[split == s] <= hi_s)).all(1)
    runs_dev, rec_dev = np.unique(df["run"].to_numpy(), return_inverse=True)
    ev_dev = g.make_events(P0, P1, y, rec_dev, split, w, rg_dev)
    assert len(ev_dev["i"]) == DEV["events"]
    from micore_fuse.descriptors import statistical_tables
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

    def scored(runs, n_rec0):
        """Per-gate held-out-pair scores of one testing block, as tep_test.score_block."""
        b = predict(m0, m1, runs, lo, hi, classes)
        names, b["rec"] = np.unique(b["run"], return_inverse=True)
        ev_b = g.make_events(b["P0"], b["P1"], b["y"], b["rec"] + n_rec0, np.zeros(len(b["y"]), int), b["w"], b["rg"])
        ev = {k: np.concatenate([ev_dev[k], ev_b[k]]) for k in ev_dev if k != "K"}
        ev["K"], ev["split"] = K, np.zeros(len(ev["i"]), int)
        n_ev = len(ev_dev["i"])
        fold = np.array([pf.get((min(a, b), max(a, b)), -1) for a, b in zip(ev["i"], ev["j"])])
        sel = n_ev + np.flatnonzero(fold[n_ev:] >= 0)
        sc = {}
        for n in LAM:
            P = np.zeros((len(sel), 3))
            for f in range(nf):
                m = fold[sel] == f
                if m.any():
                    P[m] = g.fit_predict(g.fold_blocks(ev, np.flatnonzero(fold[:n_ev] != f), sel[m], dI, dD_all, None),
                                         g.SPEC[n], LAM[n])
            sc[n] = g.score(P, BETA)
        flip = ev["o"][sel] == 2
        rec = ev["rec"][sel] - n_rec0
        seed = np.array([int(r.split(":")[1]) for r in names])
        return sc, flip, rec, len(names), seed

    def harm(scores, flip, rec, n_runs, t):
        """Per-run indicator: any accepted negative flip at threshold t."""
        return np.bincount(rec[(scores >= t) & flip], minlength=n_runs) > 0

    def per_seed(h, seed):
        u, inv = np.unique(seed, return_inverse=True)
        assert (np.bincount(inv) == len(classes)).all()
        return np.bincount(inv, weights=h) / len(classes)

    n_dev = len(runs_dev)
    tst = scored(TEST_RUNS, n_dev)
    cal = scored(CAL_RUNS, n_dev + tst[3])
    rng = stream("bootstrap")
    boot = lambda v: [float(x) for x in np.percentile([v[rng.integers(0, len(v), len(v))].mean() for _ in range(10_000)], [2.5, 97.5])]
    out = {"protocol": "docs/protocol.md Amendment 11 (D-051)", "provenance": prov, "delta": DELTA,
           "calibration_seeds": len(np.unique(cal[4])), "test_seeds": len(np.unique(tst[4])), "gates": {}}
    for n in LAM:
        s_dev = g.score(np.vstack([g.fit_predict(g.fold_blocks(ev_dev, tr, te, dI, dD_split, None), g.SPEC[n], LAM[n])
                                   for tr, te in zip(dev_trains, dev_tests)]), BETA)
        thr = [float(np.quantile(s_dev, 1 - k / 20)) for k in range(1, 20)] + [-np.inf]
        cal_h = [harm(cal[0][n], *cal[1:4], t) for t in thr]
        # self-check: run-level counts reproduce Amendment 10
        assert [int(h.sum()) for h in cal_h] == D044[n]["calibration_runs_with_harm"], n
        Ls = [per_seed(h, cal[4]) for h in cal_h]
        n_s = len(Ls[0])
        res = {"thresholds_share_accepted": [k / 20 for k in range(1, 21)],
               "calibration_mean_seed_harm": [float(L.mean()) for L in Ls],
               "calibration_max_seed_harm": [float(L.max()) for L in Ls]}
        for alpha in ALPHAS:
            p = [ltt.p_hoeffding_bentkus(float(L.mean()), n_s, alpha) for L in Ls]
            m = ltt.fixed_sequence(p, DELTA)
            r = {"certified": m >= 0, "share_accepted": (m + 1) / 20 if m >= 0 else 0.0, "p_values": p}
            if m >= 0:
                Lt = per_seed(harm(tst[0][n], *tst[1:4], thr[m]), tst[4])
                r.update(test_mean_seed_harm=float(Lt.mean()), test_seed_ci95=boot(Lt))
            # reference: Amendment 10's certified threshold, intervals at seed level
            old = D044[n][f"alpha={alpha:g}/harm"]
            if old["certified"]:
                k = round(old["share_accepted"] * 20) - 1
                ht = harm(tst[0][n], *tst[1:4], thr[k])
                assert int(ht.sum()) == old["test_runs_with_harm"], (n, alpha)
                Lt = per_seed(ht, tst[4])
                r["amendment10_threshold"] = {"share_accepted": old["share_accepted"], "test_runs_with_harm": int(ht.sum()),
                                              "test_mean_seed_harm": float(Lt.mean()), "test_seed_ci95": boot(Lt),
                                              "run_level_ci95_as_reported": old["test_harm_share_ci95"]}
            res[f"alpha={alpha:g}"] = r
        out["gates"][n] = res
    dest = ROOT / "results/tep/seed_ltt.json"
    dest.write_text(json.dumps(out, indent=1) + "\n")
    for n, r in out["gates"].items():
        for a in ALPHAS:
            v = r[f"alpha={a:g}"]
            print(n, a, {k: v[k] for k in v if k != "p_values"})


if __name__ == "__main__":
    main()
