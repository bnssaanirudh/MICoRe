"""Phase 6 (task 6.1): primary comparison on the Causal Chambers test recordings (docs/protocol.md section 6).

Opens the 20 held-out test recordings for the first time. The common override rate r* and the comparator C* are
loaded from results/phase5/development_chambers.json, chosen on development data only before any test recording
was opened (D-008). G0-G3 use the penalties already tuned there (dev-only cross-validation); each is refit once on
all development events with those penalties and scored on the 52 committed eligible pairs
(results/phase3/chambers_audit.json) in the test recordings. Test-set placebos (G3piI, G3piD, 25 permutations
each) retune on the same development pair folds under the permuted descriptor, then refit on all development data
and score on test -- "the identical procedure" as the development placebos (protocol section 7). The Holm-corrected
secondary contrasts follow Amendment 6.

Usage: phase6_test.py
Output: results/phase6/test_chambers.json
"""
import json
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from micore_fuse import gates as g
from micore_fuse.descriptors import kl_tables, standardise_table, structural_table_chambers
from micore_fuse.pipeline import chambers_test_oof
from micore_fuse.provenance import provenance
from micore_fuse.splits import stream

ROOT = Path(__file__).resolve().parents[1]
BETAS, PRIMARY_BETA, BOOT, PERMS = (1.0, 2.0, 5.0), 2.0, 10_000, 25
FULL_GRID = [(a, b, c) for a in g.GRID for b in g.GRID for c in g.GRID]
DEV = json.loads((ROOT / "results/phase5/development_chambers.json").read_text())["chambers"]
RATE = {float(k): v for k, v in DEV["common_override_rate"].items()}
COMPARATOR = DEV["comparator"]
LAM = {name: tuple(DEV["gates"][name]["penalties_class_desc_pair"]) for name in ("G0", "G1", "G1+", "G2", "G2S", "G3")}
PROV = provenance("chambers_lt_interventions_standard_v1", "chambers_ground_truth", "liuice_trainingdata_2027")


def reliability(Gx, lo, hi):
    return ((Gx >= lo) & (Gx <= hi)).all(1)


def build():
    """Development events (training, with the dev-only pair folds used for placebo tuning) and test events
    (scoring), as one combined design with a single statistical table fit on all development rows (ev['split']
    forced to 0 for every event, dev and test alike, so fold_blocks always reads that one table)."""
    o = chambers_test_oof()
    dev, dft = o["dev"], o["df_test"]
    classes = list(o["classes"])
    assert classes == DEV["classes"], "class order must match the frozen development run"
    K = len(classes)
    fam = dev["families"][dev["primary"]]
    y_dev_idx = np.searchsorted(classes, dev["y"])
    y_test_idx = np.searchsorted(classes, o["y_test"])
    rec_dev_names, rec_dev = np.unique(dev["df"]["recording"].to_numpy(), return_inverse=True)
    rec_test_names, rec_test = np.unique(dft["recording"].to_numpy(), return_inverse=True)
    n_dev_rec = len(rec_dev_names)
    Gdev, Gtest = dev["df"][dev["G"]].to_numpy(), dft[dev["G"]].to_numpy()
    lo, hi = np.percentile(Gdev, [0.5, 99.5], axis=0)
    ev_dev = g.make_events(fam["P0"], fam["P1"], y_dev_idx, rec_dev, dev["split"], np.ones(len(y_dev_idx)),
                           reliability(Gdev, lo, hi))
    ev_test = g.make_events(o["P0_test"], o["P1_test"], y_test_idx, rec_test + n_dev_rec,
                            np.zeros(len(y_test_idx), int), np.ones(len(y_test_idx)), reliability(Gtest, lo, hi))
    combined = {k: np.concatenate([ev_dev[k], ev_test[k]]) for k in ev_dev if k != "K"}
    combined["K"] = K
    combined["split"] = np.zeros(len(combined["i"]), int)  # a single statistical table, fit on all development rows
    train_idx = np.arange(len(ev_dev["i"]))
    test_idx = np.arange(len(ev_dev["i"]), len(combined["i"]))

    dI = structural_table_chambers(classes)
    XS, XSG = dev["df"][dev["S"]].to_numpy(), dev["df"][dev["S"] + dev["G"]].to_numpy()
    dD = standardise_table(np.log1p(kl_tables(XS, XSG, y_dev_idx, K, np.ones(len(y_dev_idx), bool))))[None]

    audit = json.loads((ROOT / "results/phase3/chambers_audit.json").read_text())
    idx = {c: n for n, c in enumerate(classes)}
    elig_pairs = {(min(idx[a], idx[b]), max(idx[a], idx[b])) for p in audit["pairs"] if p["eligible"] for a, b in [p["pair"]]}
    elig_keys = {a * K + b for a, b in elig_pairs}
    key_test = np.minimum(combined["i"][test_idx], combined["j"][test_idx]) * K + np.maximum(combined["i"][test_idx], combined["j"][test_idx])
    sel_test = test_idx[np.isin(key_test, list(elig_keys))]

    # dev-only pair folds, exactly as development used for tuning (results/phase3/chambers_audit.json); needed
    # to retune placebo penalties "with the identical procedure" (protocol section 7) without ever touching test.
    pf = {p: a["fold"] for a in audit["pairs"] if a["eligible"] for p in [(min(idx[c] for c in a["pair"]), max(idx[c] for c in a["pair"]))]}
    dev_key = np.minimum(ev_dev["i"], ev_dev["j"]) * K + np.maximum(ev_dev["i"], ev_dev["j"])
    dev_fold = np.array([pf.get((k // K, k % K), -1) for k in dev_key])
    dev_tests = [np.flatnonzero(dev_fold == f) for f in sorted(set(pf.values()))]
    dev_trains = [np.flatnonzero(dev_fold != f) for f in sorted(set(pf.values()))]

    T = {int(r) + n_dev_rec: int((rec_test == r).sum()) for r in range(len(rec_test_names))}
    rec_class_test = np.searchsorted(classes, [o["y_test"][rec_test == r][0] for r in range(len(rec_test_names))])
    return dict(ev=combined, train=train_idx, sel=sel_test, dI=dI, dD=dD, T=T, rec_class=rec_class_test,
                rec_names=rec_test_names, classes=classes, n_dev_rec=n_dev_rec, ev_dev=ev_dev,
                dev_trains=dev_trains, dev_tests=dev_tests, pf_count=len(elig_pairs), pf=pf)


def evaluate(st, accept_by_beta, name, extra=None):
    ev, sel = st["ev"], st["sel"]
    out = {"gate": name}
    for b in BETAS:
        a = accept_by_beta[b]
        U = g.run_utility(ev, sel, a, b, st["T"])
        out[f"beta={b:g}"] = {"utility": float(U.mean()), "override_rate": float(a.mean()),
                              "corrections_accepted": int(((ev["o"][sel] == 1) & a).sum()),
                              "flips_accepted": int(((ev["o"][sel] == 2) & a).sum())}
        if b == PRIMARY_BETA:
            out["per_recording_utility"] = U.tolist()
    out.update(extra or {})
    return out


def boot_dist(diff, strat, rng, n=BOOT):
    """Recording-clustered bootstrap, stratified by class only where that class has more than one recording
    (protocol section 105); classes with exactly one recording are pooled into one ordinary-bootstrap group, since
    a singleton "stratum" resampled on its own always returns the same recording and gives a zero-width interval."""
    uniq, counts = np.unique(strat, return_counts=True)
    groups = [np.flatnonzero(strat == s) for s, c in zip(uniq, counts) if c > 1]
    singles = np.flatnonzero(np.isin(strat, uniq[counts == 1]))
    if len(singles):
        groups.append(singles)
    out = np.empty(n)
    for b in range(n):
        out[b] = np.concatenate([diff[rng.choice(m, len(m))] for m in groups]).mean()
    return out


def two_sided_p(dist):
    return min(1.0, 2 * min((dist <= 0).mean(), (dist >= 0).mean()))


def holm(pvals):
    """Holm step-down; returns adjusted p-values in the original order (D-034, protocol Amendment 6)."""
    order = np.argsort(pvals)
    adj, running, m = np.empty(len(pvals)), 0.0, len(pvals)
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvals[idx])
        adj[idx] = min(running, 1.0)
    return adj.tolist()


def run():
    st = build()
    ev, sel, T = st["ev"], st["sel"], st["T"]
    P = lambda c: ev["phi"][sel][:, c]
    base = {"B3": {b: P(3) - b * P(2) for b in BETAS}, "B2": {b: P(5) for b in BETAS}}
    results = {"B0": evaluate(st, {b: np.zeros(len(sel), bool) for b in BETAS}, "B0"),
               "B1": evaluate(st, {b: np.ones(len(sel), bool) for b in BETAS}, "B1"),
               "Oracle": evaluate(st, {b: ev["o"][sel] == 1 for b in BETAS}, "Oracle")}
    for name, sc in base.items():
        results[name] = evaluate(st, {b: g.accept_top(sc[b], RATE[b]) for b in BETAS}, name)
    for name, lam in LAM.items():
        fb = g.fold_blocks(ev, st["train"], sel, st["dI"], st["dD"])
        Pm = g.fit_predict(fb, g.SPEC[name], lam)
        results[name] = evaluate(st, {b: g.accept_top(g.score(Pm, b), RATE[b]) for b in BETAS}, name,
                                 {"penalty_source": "results/phase5/development_chambers.json (dev-only tuning)", "penalties_class_desc_pair": list(lam)})

    U = {n: np.array(results[n]["per_recording_utility"]) for n in results}
    rng = stream("bootstrap")
    contrasts = {}
    for a, b in (("G3", COMPARATOR), ("G3", "G1+"), ("G3", "G2S"), ("G3", "G2"), ("G2", "G1+"), ("G2S", "G1+"), ("G3", "B3")):
        d = U[a] - U[b]
        dist = boot_dist(d, st["rec_class"], rng)
        contrasts[f"{a}-{b}"] = {"mean": float(d.mean()), "ci95": [float(np.percentile(dist, 2.5)), float(np.percentile(dist, 97.5))],
                                 "sd_per_recording": float(d.std(ddof=1)), "p_bootstrap_two_sided": two_sided_p(dist)}
    d_primary = U["G3"] - U[COMPARATOR]
    mde = float(2.80 * d_primary.std(ddof=1) / np.sqrt(20))

    # test-set placebos (D-034, Amendment 6): retune G3's penalties on the dev-only pair folds under the permuted
    # descriptor (identical procedure to the development placebos), then refit on all dev data and score on test.
    K = len(st["classes"])
    a_idx, b_idx = np.arange(K * K) // K, np.arange(K * K) % K
    evd = st["ev_dev"]
    n_pair = np.bincount(evd["key"], minlength=K * K)[np.minimum(a_idx, b_idx) * K + np.maximum(a_idx, b_idx)]
    pid_dev = evd["i"] * K + evd["j"]
    cnt = np.bincount(pid_dev, minlength=K * K)
    rg_pair = np.where(cnt > 0, np.bincount(pid_dev, weights=evd["phi"][:, 7], minlength=K * K) / np.maximum(cnt, 1), 1.0) >= 0.5
    strat = g.pair_strata(n_pair, rg_pair, K)
    prng = stream("placebo")
    jobs = [(blk, g.permute_within(strat, prng)) for blk in ("I", "D") for _ in range(PERMS)]

    def one(blk, donor):
        donor_I, donor_D = (donor, None) if blk == "I" else (None, donor)
        fbs = [g.fold_blocks(ev, tr, te, st["dI"], st["dD"], donor_I, donor_D) for tr, te in zip(st["dev_trains"], st["dev_tests"])]
        lam, _, _ = g.tune(fbs, ev, st["dev_tests"], g.SPEC["G3"], FULL_GRID, jobs=1)
        fb_final = g.fold_blocks(ev, st["train"], sel, st["dI"], st["dD"], donor_I, donor_D)
        Pm = g.fit_predict(fb_final, g.SPEC["G3"], lam)
        a = g.accept_top(g.score(Pm, PRIMARY_BETA), RATE[PRIMARY_BETA])
        return blk, g.run_utility(ev, sel, a, PRIMARY_BETA, T), list(lam)

    res = Parallel(n_jobs=-1)(delayed(one)(b, d) for b, d in jobs)
    u3_rec = U["G3"]
    placebos, secondary2 = {}, {}
    for blk in ("I", "D"):
        rows = [r for r in res if r[0] == blk]
        Urs = np.array([r[1] for r in rows])  # (PERMS, 20)
        means = Urs.mean(1)
        placebos[f"G3pi{blk}"] = {"permutations": len(means), "utility_mean": float(means.mean()), "utility_sd": float(means.std()),
                                  "utility_q05_q95": [float(np.percentile(means, 5)), float(np.percentile(means, 95))],
                                  "G3_minus_mean": float(u3_rec.mean() - means.mean()), "share_placebos_at_least_G3": float((means >= u3_rec.mean()).mean()),
                                  "per_permutation_per_recording_utility": Urs.tolist()}
        d = u3_rec - Urs.mean(0)
        dist = boot_dist(d, st["rec_class"], rng)
        secondary2[f"G3-G3pi{blk}"] = {"mean": float(d.mean()), "ci95": [float(np.percentile(dist, 2.5)), float(np.percentile(dist, 97.5))], "p_bootstrap_two_sided": two_sided_p(dist)}

    fam1, fam2 = ["G3-G1+", "G3-G2S"], ["G3-G3piI", "G3-G3piD"]
    holm_adj = {}
    for n, p in zip(fam1, holm([contrasts[n]["p_bootstrap_two_sided"] for n in fam1])):
        holm_adj[n] = p
    for n, p in zip(fam2, holm([secondary2[n]["p_bootstrap_two_sided"] for n in fam2])):
        holm_adj[n] = p

    primary_p = contrasts[f"G3-{COMPARATOR}"]
    out = {"classes": st["classes"], "events_scored": int(len(sel)), "pairs_scored": st["pf_count"], "recordings": len(st["rec_names"]),
           "common_override_rate_source": "results/phase5/development_chambers.json", "common_override_rate": DEV["common_override_rate"],
           "comparator_source": "results/phase5/development_chambers.json", "comparator": COMPARATOR, "gates": results,
           "contrasts_beta2": contrasts, "secondary_placebo_contrasts_beta2": secondary2, "holm_adjusted_p": holm_adj,
           "mde_primary": mde, "mde_threshold": 0.02,
           "primary_endpoint": {"contrast": f"G3-{COMPARATOR}", "mean": primary_p["mean"], "ci95": primary_p["ci95"],
                                "mde": mde, "supported": bool(mde <= 0.02 and not (primary_p["ci95"][0] <= 0 <= primary_p["ci95"][1]))},
           "placebos": placebos}
    return out


if __name__ == "__main__":
    out = {"protocol": "docs/protocol.md (tag protocol-v1) + Amendments 4-6", "perms": PERMS, "provenance": PROV, "chambers_test": run()}
    dest = ROOT / "results/phase6/test_chambers.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1) + "\n")
    r = out["chambers_test"]
    print(f"== chambers test: {r['events_scored']} events, {r['pairs_scored']} pairs, {r['recordings']} recordings, comparator={r['comparator']}")
    for n, v in r["gates"].items():
        print(f"{n:7s} U2={v['beta=2']['utility']:+.4f} rate={v['beta=2']['override_rate']:.2f}")
    for n, v in r["contrasts_beta2"].items():
        print(f"  {n:8s} {v['mean']:+.4f} {v['ci95']} p={v['p_bootstrap_two_sided']:.4f}")
    print("  Holm-adjusted:", {k: round(v, 4) for k, v in r["holm_adjusted_p"].items()})
    print("  MDE", r["mde_primary"], "primary endpoint supported:", r["primary_endpoint"]["supported"])
    for n, v in r["placebos"].items():
        print(" ", n, {k: (round(x, 4) if isinstance(x, float) else x) for k, x in v.items()})
    for n, v in r["secondary_placebo_contrasts_beta2"].items():
        print(" ", n, {k: round(x, 4) if isinstance(x, float) else x for k, x in v.items()})
