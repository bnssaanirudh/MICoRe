"""Protocol section 6 secondary analyses that had never been run (docs/protocol.md Amendment 12, D-082).

Written after every test result was known: late, descriptive completions that leave the primary analysis unchanged. The frozen
development, held-out and shift results are reproduced through the same code first; any mismatch stops the run.

Usage: python -m experiments.phase6_protocol_completion
Output: results/phase6/protocol_completion.json
"""
import json
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from experiments.phase6_protocol_sensitivity import above_floor, dev_threshold
from micore_fuse import gates as g
from micore_fuse import pipeline
from micore_fuse.data import liuice as li
from micore_fuse.descriptors import (kl_tables, standardise_table, statistical_tables, structural_table_chambers,
                                     structural_table_liuice)
from micore_fuse.provenance import provenance
from micore_fuse.splits import liuice_class, pair_folds, stream
from micore_fuse.stats import cluster_boot

ROOT = Path(__file__).resolve().parents[1]
BETA, BINS, JOBS = 2.0, 15, 4
GATES = ("G1+", "G2S", "G3")
FULL_GRID = [(a, b, c) for a in g.GRID for b in g.GRID for c in g.GRID]
LEVELS, DRAWS = (1, 2, 4, 8, None), 5  # recordings per class; None = all
read = lambda f: json.loads((ROOT / "results" / f).read_text())


def calibration(P, y, w):
    """Weighted macro-F1, top-label ECE, multiclass Brier score and log loss; y holds column indices of P."""
    w = w / w.sum()
    conf, hit = P.max(1), P.argmax(1) == y
    b = np.minimum((conf * BINS).astype(int), BINS - 1)
    ece = sum(abs((w * (hit - conf))[b == k].sum()) for k in range(BINS))
    return {"macro_f1": float(f1_score(y, P.argmax(1), average="macro", sample_weight=w)), "ece": float(ece),
            "brier": float((w * ((P - np.eye(P.shape[1])[y]) ** 2).sum(1)).sum()),
            "log_loss": float(-(w * np.log(np.clip(P[np.arange(len(y)), y], 1e-15, 1))).sum())}


def native(P, y, nominal):
    """FAR, TDR, FIA and total score per window, following the organisers' definitions."""
    det, fault = P.argmax(1) != nominal, y != nominal
    hit = det & fault
    F = np.delete(P, nominal, axis=1)
    true = (y - (y > nominal))[hit]
    far, tdr = det[~fault].mean(), det[fault].mean()
    fia = (F[hit][np.arange(hit.sum()), true] / F[hit].sum(1)).mean()
    return {"FAR": float(far), "TDR": float(tdr), "FIA": float(fia), "score": float((1 - far + tdr + fia) / 3)}


def in_range(X, lo, hi):
    return ((X >= lo) & (X <= hi)).all(1)


def pair_key(a, b, K):
    return min(a, b) * K + max(a, b)


def development(o, family, bench, pf=None):
    """Development events, descriptor tables and pair folds, as phase5_development.py. pf = None repeats the support audit."""
    fam, df, split = o["families"][family], o["df"], o["split"]
    classes = list(fam["classes"])
    K, y = len(classes), np.searchsorted(classes, o["y"])
    names, rec = np.unique(df["recording"].to_numpy(), return_inverse=True)
    if bench == "chambers":
        XS, XG, dI = df[o["S"]].to_numpy(), df[o["G"]].to_numpy(), structural_table_chambers(classes)
        rec_class = np.array([y[rec == r][0] for r in range(len(names))])
    else:
        XS, XG = df[li.feature_names(li.S0)].to_numpy(), df[li.feature_names(li.G)].to_numpy()
        dI, rec_class = structural_table_liuice(classes), np.searchsorted(classes, [liuice_class(r) for r in names])
    rg = np.zeros(len(y))
    for s in np.unique(split):
        rg[split == s] = in_range(XG[split == s], *np.percentile(XG[split != s], [0.5, 99.5], axis=0))
    ev = g.make_events(fam["P0"], fam["P1"], y, rec, split, np.ones(len(y)) if o["w"] is None else o["w"], rg)
    if pf is None:  # protocol section 4: at least 20 events from at least 2 recordings, folds stratified by structural status
        sig = read("structure/chambers_signatures.json")["pairs"]
        status = {tuple(r["pair"]): "gained" if r["gained"] else "never" if not r["I_SG"] else "other" for r in sig}
        ok = [k for k in np.unique(ev["key"]) if (ev["key"] == k).sum() >= 20 and len(np.unique(ev["rec"][ev["key"] == k])) >= 2]
        folds = pair_folds({(p := tuple(sorted((classes[k // K], classes[k % K])))): status[p] for k in ok})
        pf = {pair_key(classes.index(a), classes.index(b), K): f for (a, b), f in folds.items()}
    ef = np.array([pf.get(k, -1) for k in ev["key"]])
    n = range(max(pf.values()) + 1)
    return {"ev": ev, "dI": dI, "dD": statistical_tables(XS, np.hstack([XS, XG]), y, K, split), "pf": pf, "K": K, "classes": classes,
            "tests": [np.flatnonzero(ef == f) for f in n], "trains": [np.flatnonzero(ef != f) for f in n], "y": y,
            "T": {r: int((rec == r).sum()) for r in range(len(names))}, "names": names, "rec_class": rec_class}


def b3(phi):
    return phi[:, 3] - BETA * phi[:, 2]


def dev_scores(d, lams, tune=False):
    """Held-out-pair scores on development events (order: concatenated test folds), and the penalties used."""
    sel, out, used = np.concatenate(d["tests"]), {}, {}
    fbs = [g.fold_blocks(d["ev"], tr, te, d["dI"], d["dD"]) for tr, te in zip(d["trains"], d["tests"])]
    for n in GATES:
        if tune:
            used[n], Ps, _ = g.tune(fbs, d["ev"], d["tests"], g.SPEC[n], FULL_GRID, JOBS)
        else:
            used[n], Ps = lams[n], [g.fit_predict(fb, g.SPEC[n], lams[n]) for fb in fbs]
        out[n] = g.score(np.vstack(Ps), BETA)
    return sel, {"B3": b3(d["ev"]["phi"][sel])} | out, used


def frozen_lams(dev):
    return {n: tuple(dev["gates"][n]["penalties_class_desc_pair"]) for n in GATES}


def report(ev, sel, T, strat, scores, rate, thr, comparator, rules):
    """Utility, harm and G3 contrasts under each acceptance rule."""
    key, rec, o = ev["key"][sel], ev["rec"][sel], ev["o"][sel]
    ok, every, res = above_floor(key, rec), np.ones(len(sel), bool), {}
    for rule in rules:
        m = ok if "floor" in rule else every
        acc = {"B1": m.copy()}
        for n, s in scores.items():
            a = np.zeros(len(s), bool)
            a[m] = s[m] >= thr[n] if "threshold" in rule else g.accept_top(s[m], rate)
            acc[n] = a
        U = {n: g.run_utility(ev, sel, a, BETA, T) for n, a in acc.items()}
        rng = stream("bootstrap")
        ci = {}
        for n in dict.fromkeys((comparator, "B3", "B1")):
            d = U["G3"] - U[n]
            ci[f"G3-{n}"] = {"mean": float(d.mean()), "ci95": np.percentile(cluster_boot(d, strat, rng), [2.5, 97.5]).tolist()}
        res[rule] = {"events": int(m.sum()), "pairs": int(len(np.unique(key[m]))), "contrasts": ci, "gates": {
            n: {"utility": float(U[n].mean()), "override_rate": float(a[m].mean()) if m.any() else 0.0,
                "corrections_accepted": int((a & (o == 1)).sum()), "flips_accepted": int((a & (o == 2)).sum()),
                "recordings_with_a_flip": int(len(np.unique(rec[a & (o == 2)])))} for n, a in acc.items()}}
    return res


def chambers_heldout(o, fitted, family, d, lams):
    """Held-out-pair scores on the test recordings, as phase6_heldout.py: one descriptor table fitted on all development rows."""
    df, dft, classes, K = o["df"], fitted["df_test"], d["classes"], d["K"]
    XS, XG, Gt = df[o["S"]].to_numpy(), df[o["G"]].to_numpy(), dft[o["G"]].to_numpy()
    lo, hi = np.percentile(XG, [0.5, 99.5], axis=0)
    names, rec = np.unique(dft["recording"].to_numpy(), return_inverse=True)
    yt, n_dev, fam = np.searchsorted(classes, fitted["y_test"]), len(d["names"]), o["families"][family]
    tr = g.make_events(fam["P0"], fam["P1"], d["y"], np.unique(df["recording"], return_inverse=True)[1], o["split"], np.ones(len(d["y"])), in_range(XG, lo, hi))
    te = g.make_events(fitted["P0_test"], fitted["P1_test"], yt, rec + n_dev, np.zeros(len(yt), int), np.ones(len(yt)), in_range(Gt, lo, hi))
    ev = {k: np.concatenate([tr[k], te[k]]) for k in tr if k != "K"} | {"K": K}
    ev["split"] = np.zeros(len(ev["i"]), int)
    dD = standardise_table(np.log1p(kl_tables(XS, np.hstack([XS, XG]), d["y"], K, np.ones(len(d["y"]), bool))))[None]
    fold = np.array([d["pf"].get(k, -1) for k in ev["key"]])
    sel = np.flatnonzero((np.arange(len(fold)) >= len(tr["i"])) & (fold >= 0))
    scores = {"B3": b3(ev["phi"][sel])}
    for n in GATES:
        P = np.zeros((len(sel), 3))
        for f, train in enumerate(d["trains"]):
            m = fold[sel] == f
            if m.any():
                P[m] = g.fit_predict(g.fold_blocks(ev, train, sel[m], d["dI"], dD), g.SPEC[n], lams[n])
        scores[n] = g.score(P, BETA)
    T = {r + n_dev: int((rec == r).sum()) for r in range(len(names))}
    return ev, sel, T, np.array([yt[rec == r][0] for r in range(len(names))]), scores


def chambers(out):
    # solver run to convergence for the non-selected family only; the frozen HGB family is untouched (Amendment 12)
    pipeline.FAMILIES = pipeline.FAMILIES | {"logreg": [(f"C={c}", lambda c=c: LogisticRegression(C=c, max_iter=20000, tol=1e-7))
                                                        for c in (0.01, 0.1, 1, 10)]}
    o = pipeline.chambers_oof()
    assert o["primary"] == "hgb"
    dev, test, audit = read("phase5/development_chambers.json")["chambers"], read("phase6/test_chambers_heldout.json")["chambers_test_heldout"], read("phase3/chambers_audit.json")
    cal = out["calibration"]
    for family in ("hgb", "logreg"):
        fam = o["families"][family]
        original, pipeline.chambers_oof = pipeline.chambers_oof, lambda root=None, f=family: o | {"primary": f}
        fitted = pipeline.chambers_test_oof()
        pipeline.chambers_oof = original
        classes = list(fam["classes"])
        idx = lambda y: np.searchsorted(classes, y)
        for h, P, Pt in (("f0", fam["P0"], fitted["P0_test"]), ("f1", fam["P1"], fitted["P1_test"])):
            cal[f"chambers_development/{family}/{h}"] = calibration(P, idx(o["y"]), np.ones(len(P)))
            cal[f"chambers_test/{family}/{h}"] = calibration(Pt, idx(fitted["y_test"]), np.ones(len(Pt)))
        if family == "hgb":
            pf = {pair_key(*(classes.index(c) for c in p["pair"]), len(classes)): p["fold"] for p in audit["pairs"] if p["eligible"]}
            assert development(o, family, "chambers")["pf"] == pf, "the support audit does not reproduce the committed pair folds"
            d = development(o, family, "chambers", pf)
            lams, rate = frozen_lams(dev), dev["common_override_rate"]["2"]
            sel, s, _ = dev_scores(d, lams)
            check(d["ev"], sel, d["T"], s, rate, dev["gates"], "chambers development")
            ev, tsel, T, _, ts = chambers_heldout(o, fitted, family, d, lams)
            check(ev, tsel, T, ts, rate, test["gates"], "chambers held-out")
            continue
        d = development(o, family, "chambers")
        sel, s, lams = dev_scores(d, None, tune=True)
        u = g.utility(d["ev"], BETA)[sel]
        rate = g.best_rate(s["B3"], u)
        du = {n: float(g.run_utility(d["ev"], sel, g.accept_top(x, rate), BETA, d["T"]).mean()) for n, x in s.items()}
        comparator = "G2S" if du["G2S"] - du["G1+"] >= 1e-3 else "G1+"
        thr = {n: dev_threshold(x, rate) for n, x in s.items()} if rate else {n: np.inf for n in s}
        ev, tsel, T, strat, ts = chambers_heldout(o, fitted, family, d, lams)
        out["nonselected_family_chambers"] = {
            "family": "logreg", "f0_f1_labels": [fam["f0"], fam["f1"]], "eligible_pairs": len(d["pf"]), "common_override_rate": rate,
            "comparator": comparator, "development_utility": du, "penalties_class_desc_pair": {n: list(v) for n, v in lams.items()},
            "development_thresholds": thr, "recordings": len(T),
            "test": report(ev, tsel, T, strat, ts, rate, thr, comparator, ("as_run", "floor_dev_threshold"))}


def check(ev, sel, T, scores, rate, gates, what):
    for n, s in scores.items():
        got = float(g.run_utility(ev, sel, g.accept_top(s, rate), BETA, T).mean())
        want = gates[n]["beta=2"]["utility"]
        assert abs(got - want) < 1e-9, (what, n, got, want)


def liuice(out):
    from experiments import phase6_h5 as h5  # checks the raw-data manifest on import
    dev, frozen = h5.DEV, read("phase6/h5_liuice.json")["studies"]
    o = pipeline.liuice_oof()
    fam, C, rate, lams = o["families"]["hgb"], dev["comparator"], h5.RATE, frozen_lams(dev)
    classes = list(fam["classes"])
    K, nominal = len(classes), classes.index("nominal")
    for family, f in o["families"].items():
        for h in ("f0", "f1"):
            out["calibration"][f"liuice_grouped_folds/{family}/{h}"] = calibration(f[f"P{h[1]}"], np.searchsorted(classes, o["y"]), o["w"])
    pairs = pair_folds({(a, b): "nominal" if "nominal" in (classes[a], classes[b]) else "fault" for a in range(K) for b in range(a + 1, K)})
    d = development(o, "hgb", "liuice", {pair_key(a, b, K): f for (a, b), f in pairs.items()})
    ev, y = d["ev"], d["y"]
    sel, s, _ = dev_scores(d, lams)
    check(ev, sel, d["T"], s, rate, dev["gates"], "liuice development")
    thr = {n: dev_threshold(x, rate) for n, x in s.items()}

    def gated(P0, P1, rows, accept):
        P = P0.copy()
        P[rows[accept]] = P1[rows[accept]]
        return P

    nat = {"grouped_folds": {"f0": native(fam["P0"], y, nominal), "f1": native(fam["P1"], y, nominal)} | {
        n: native(gated(fam["P0"], fam["P1"], ev["row"][sel], g.accept_top(s[n], rate)), y, nominal) for n in ("B3", C, "G3")}}
    out["liuice_shift"] = {"comparator": C, "override_rate": rate, "development_thresholds": thr, "studies": {}}
    for name, is_test in h5.STUDIES.items():
        p = h5.prepare(is_test)
        scores = {"B3": b3(p["ev"]["phi"][p["sel"]])} | p["scores"]
        r = report(p["ev"], p["sel"], p["T"], p["strat"], scores, rate, thr, C, ("as_run", "floor", "dev_threshold", "floor_dev_threshold"))
        for n in (C, "G3"):
            assert abs(r["as_run"]["gates"][n]["utility"] - frozen[name]["utility"][n]) < 1e-9, (name, n)
        out["liuice_shift"]["studies"][name] = {"recordings": len(p["T"])} | r
        rows = p["ev"]["row"][p["sel"]]
        nat[name] = {"f0": native(p["P0"], p["y"], nominal), "f1": native(p["P1"], p["y"], nominal)} | {
            n: native(gated(p["P0"], p["P1"], rows, scores[n] >= thr[n]), p["y"], nominal) for n in ("B3", C, "G3")}
    out["liuice_native_metrics"] = {"unit": "window", "gated_rows": "grouped_folds: top r*; shift studies: development-fixed threshold"} | nat

    # recording-count curve: gate training events limited to n recordings per class, from other recording folds and other pair folds
    rec_fold = np.array([o["rec"][r]["fold"] for r in d["names"]])
    rng, jobs = stream("learning_curve_liuice"), []
    for n in LEVELS:
        for draw in range(DRAWS if n else 1):
            for rf in range(5):
                keep = []
                for c in range(K):
                    pool = np.flatnonzero((rec_fold != rf) & (d["rec_class"] == c))
                    keep += pool.tolist() if n is None or len(pool) <= n else rng.choice(pool, n, replace=False).tolist()
                usable = np.isin(ev["rec"], keep)
                for tr, te in zip(d["trains"], d["tests"]):
                    test = te[rec_fold[ev["rec"][te]] == rf]
                    if len(test):
                        jobs.append((n, draw, tr[usable[tr]], test))
    lc_gates = tuple(dict.fromkeys(("G3", C, "G1+")))

    def fit(tr, te):
        fb = g.fold_blocks(ev, tr, te, d["dI"], d["dD"])
        return {x: g.score(g.fit_predict(fb, g.SPEC[x], lams[x]), BETA) for x in lc_gates}

    fits = Parallel(n_jobs=JOBS)(delayed(fit)(tr, te) for _, _, tr, te in jobs)
    curve = {}
    for n in LEVELS:
        U = {x: [] for x in lc_gates}
        for draw in range(DRAWS if n else 1):
            mine = [(te, f) for (m, q, _, te), f in zip(jobs, fits) if (m, q) == (n, draw)]
            order = np.concatenate([te for te, _ in mine])
            assert len(order) == len(sel) == len(np.unique(order))
            for x in lc_gates:
                a = g.accept_top(np.concatenate([f[x] for _, f in mine]), rate)
                U[x].append(g.run_utility(ev, order, a, BETA, d["T"]))
        U = {x: np.mean(v, axis=0) for x, v in U.items()}
        rb = stream("bootstrap")
        curve[str(n or "all")] = {"utility": {x: float(v.mean()) for x, v in U.items()}, "contrasts": {
            f"G3-{x}": {"mean": float((U["G3"] - U[x]).mean()),
                        "ci95": np.percentile(cluster_boot(U["G3"] - U[x], d["rec_class"], rb), [2.5, 97.5]).tolist()} for x in lc_gates[1:]}}
    out["liuice_recording_curve"] = {"draws": DRAWS, "recordings_per_class": {c: int((d["rec_class"] == k).sum()) for k, c in enumerate(classes)}, "levels": curve}


def main():
    out = {"status": "late descriptive completion of protocol section 6 items, run after every test result was known (Amendment 12, D-082)",
           "provenance": provenance("chambers_lt_interventions_standard_v1", "chambers_ground_truth", "liuice_trainingdata_2027"),
           "beta": BETA, "ece_bins": BINS, "calibration": {}}
    chambers(out)
    liuice(out)
    (ROOT / "results/phase6/protocol_completion.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "provenance"}, indent=1))


if __name__ == "__main__":
    main()
