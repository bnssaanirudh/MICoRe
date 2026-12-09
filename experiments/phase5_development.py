"""Phase 5 (tasks 5.1-5.5): gate family on DEVELOPMENT data, held-out pairs scored under the committed pair folds.

Usage: phase5_development.py --bench chambers|liuice [--perms N] [--budget full|draws]
(Amendment 4: tune on all 125 penalty triples, 25 permutations per placebo block; the original 25-draw budget with 100 permutations is --budget draws --perms 100)
Chambers: development recordings only, pair folds from results/phase3/chambers_audit.json. LiU-ICE: exploratory, 5 pair folds
over its 10 class pairs. Output: results/phase5/development_<bench>.json (includes the comparator C* chosen by the frozen rule, D-008).
Gates G4 and G5 need MSO residual generators and are not part of this run (see decisions.md D-030).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from micore_fuse import gates as g
from micore_fuse.data import liuice as li
from micore_fuse.descriptors import (statistical_tables, structural_table_chambers, structural_table_liuice)
from micore_fuse.pipeline import chambers_oof, liuice_oof
from micore_fuse.provenance import provenance
from micore_fuse.splits import liuice_class, pair_folds, stream

ROOT = Path(__file__).resolve().parents[1]
BETAS, PRIMARY_BETA, N_DRAWS, BOOT = (1.0, 2.0, 5.0), 2.0, 25, 10_000
ap = argparse.ArgumentParser()
ap.add_argument("--perms", type=int, default=100)
ap.add_argument("--bench", required=True, choices=["chambers", "liuice"])
ap.add_argument("--budget", choices=["full", "draws"], default="full",
                help="full: all 125 penalty triples (protocol Amendment 4, primary); draws: the original 25 random draws (sensitivity)")
ap.add_argument("--out", default=None)
args = ap.parse_args()
PROV = provenance("chambers_lt_interventions_standard_v1", "chambers_ground_truth", "liuice_trainingdata_2027")


def reliability(Gx, split):
    """1 where every G value lies inside the 0.5-99.5 percentile range of the rows outside its own split (label-free)."""
    rg = np.zeros(len(Gx))
    for s in np.unique(split):
        lo, hi = np.percentile(Gx[split != s], [0.5, 99.5], axis=0)
        m = split == s
        rg[m] = ((Gx[m] >= lo) & (Gx[m] <= hi)).all(1)
    return rg


def setup(bench):
    if bench == "chambers":
        o = chambers_oof()
        df, split = o["df"], o["split"]
        XS, XG = df[o["S"]].to_numpy(), df[o["G"]].to_numpy()
        rec_names = df["recording"].to_numpy()
        fam = o["families"][o["primary"]]
        classes = fam["classes"]
        dI = structural_table_chambers(list(classes))
        audit = json.loads((ROOT / "results/phase3/chambers_audit.json").read_text())
        idx = {c: n for n, c in enumerate(classes)}
        pf = {tuple(sorted((idx[a], idx[b]))): p["fold"] for p in audit["pairs"] if p["eligible"] for a, b in [p["pair"]]}
        status = {tuple(sorted((idx[a], idx[b]))): p["structure"] for p in audit["pairs"] if p["eligible"] for a, b in [p["pair"]]}
    else:
        o = liuice_oof()
        df, split = o["df"], o["split"]
        XS, XG = df[li.feature_names(li.S0)].to_numpy(), df[li.feature_names(li.G)].to_numpy()
        rec_names = df["recording"].to_numpy()
        fam = o["families"][o["primary"]]
        classes = fam["classes"]
        dI = structural_table_liuice(list(classes))
        pairs = [(a, b) for a in range(len(classes)) for b in range(a + 1, len(classes))]
        strata = {p: "nominal" if "nominal" in (classes[p[0]], classes[p[1]]) else "fault" for p in pairs}
        pf = {tuple(p): f for p, f in pair_folds(strata).items()}
        status = strata
    y = np.searchsorted(classes, o["y"])
    recs, rec = np.unique(rec_names, return_inverse=True)
    T = {r: int((rec == r).sum()) for r in range(len(recs))}
    ev = g.make_events(fam["P0"], fam["P1"], y, rec, split, np.ones(len(y)) if o["w"] is None else o["w"], reliability(XG, split))
    dD = statistical_tables(XS, np.hstack([XS, XG]), y, len(classes), split)
    # recording-level stratum for the bootstrap: the class of the recording
    # (LiU-ICE windows before onset are labelled nominal, so the class comes from the recording name, not its first window)
    rec_class = (np.array([y[rec == r][0] for r in range(len(recs))]) if bench == "chambers"
                 else np.searchsorted(classes, [liuice_class(r) for r in recs]))
    return ev, dI, dD, pf, status, T, rec_class, list(classes), len(recs)


def folds_of(ev, pf):
    ef = np.array([pf.get((min(a, b), max(a, b)), -1) for a, b in zip(ev["i"], ev["j"])])
    tests = [np.flatnonzero(ef == f) for f in sorted(set(pf.values()))]
    trains = [np.flatnonzero(ef != f) for f in sorted(set(pf.values()))]
    return ef, tests, trains


def run_gate(ev, dI, dD, trains, tests, spec, lams, donor_I=None, donor_D=None, jobs=1):
    fbs = [g.fold_blocks(ev, tr, te, dI, dD, donor_I, donor_D) for tr, te in zip(trains, tests)]
    lam, Ps, ll = g.tune(fbs, ev, tests, spec, lams, jobs)
    return lam, np.vstack(Ps), ll


def boot_ci(diff, strat, rng, n=BOOT):
    """95% percentile interval of the mean per-recording difference; recordings resampled within their class."""
    groups = [np.flatnonzero(strat == s) for s in np.unique(strat)]
    out = np.empty(n)
    for b in range(n):
        out[b] = np.concatenate([diff[rng.choice(m, len(m))] for m in groups]).mean()
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def run(bench):
    ev, dI, dD, pf, status, T, rec_class, classes, n_rec = setup(bench)
    K = len(classes)
    ef, tests, trains = folds_of(ev, pf)
    sel = np.concatenate(tests)
    full = [(a, b, c) for a in g.GRID for b in g.GRID for c in g.GRID]
    lams = full if args.budget == "full" else g.draws(stream("gate_tuning"), N_DRAWS)
    sub = {k: v[sel] if isinstance(v, np.ndarray) and len(v) == len(ev["i"]) else v for k, v in ev.items()}
    st_of = np.array([status[(min(a, b), max(a, b))] for a, b in zip(ev["i"][sel], ev["j"][sel])])

    def evaluate(accept_by_beta, name, extra=None):
        out = {"gate": name}
        for b in BETAS:
            a = accept_by_beta[b]
            U = g.run_utility(ev, sel, a, b, T)
            out[f"beta={b:g}"] = {"utility": float(U.mean()), "override_rate": float(a.mean()),
                                  "corrections_accepted": int(((ev["o"][sel] == 1) & a).sum()),
                                  "flips_accepted": int(((ev["o"][sel] == 2) & a).sum())}
            if b == PRIMARY_BETA:
                out["per_recording_utility"] = U.tolist()
                out["utility_by_structure"] = {s: float(g.run_utility(ev, sel[st_of == s], a[st_of == s], b, T).mean())
                                               for s in sorted(set(st_of))}
        out.update(extra or {})
        return out

    P = lambda c: ev["phi"][sel][:, c]  # p0(i), p0(j), p1(i), p1(j), margin0, margin1
    u = {b: g.utility(sub, b) for b in BETAS}
    base = {"B3": {b: P(3) - b * P(2) for b in BETAS}, "B2": {b: P(5) for b in BETAS}}
    rate = {b: g.best_rate(base["B3"][b], u[b]) for b in BETAS}  # common override rate r* per beta
    results = {"B0": evaluate({b: np.zeros(len(sel), bool) for b in BETAS}, "B0"),
               "B1": evaluate({b: np.ones(len(sel), bool) for b in BETAS}, "B1"),
               "Oracle": evaluate({b: sub["o"] == 1 for b in BETAS}, "Oracle")}
    for name, sc in base.items():
        results[name] = evaluate({b: g.accept_top(sc[b], rate[b]) for b in BETAS}, name)
    heldout_P = {}
    for name, spec in g.SPEC.items():
        lam, Pm, ll = run_gate(ev, dI, dD, trains, tests, spec, lams)
        heldout_P[name] = Pm
        results[name] = evaluate({b: g.accept_top(g.score(Pm, b), rate[b]) for b in BETAS}, name,
                                 {"penalties_class_desc_pair": list(lam), "heldout_logloss": ll})
    # sensitivity to the tuning budget, only when the primary budget is the 25 random draws (Amendment 4 made the full grid primary)
    grid = {}
    for name, spec in (g.SPEC.items() if args.budget == "draws" else []):
        lam, Pm, ll = run_gate(ev, dI, dD, trains, tests, spec, full, jobs=-1)
        grid[name] = {"utility": float(g.run_utility(ev, sel, g.accept_top(g.score(Pm, PRIMARY_BETA), rate[PRIMARY_BETA]), PRIMARY_BETA, T).mean()),
                      "heldout_logloss": ll, "penalties_class_desc_pair": list(lam),
                      "per_recording_utility": g.run_utility(ev, sel, g.accept_top(g.score(Pm, PRIMARY_BETA), rate[PRIMARY_BETA]), PRIMARY_BETA, T).tolist()}
    # comparator rule (D-008): better of G1+ and G2S by mean development utility at beta = 2; a difference below 1e-3 goes to G1+
    u1, u2 = (results[n]["beta=2"]["utility"] for n in ("G1+", "G2S"))
    comparator = "G2S" if u2 - u1 >= 1e-3 else "G1+"
    U = {n: np.array(results[n]["per_recording_utility"]) for n in results}
    rng = stream("bootstrap")
    contrasts = {}
    for a, b in (("G3", comparator), ("G3", "G1+"), ("G3", "G2S"), ("G3", "G2"), ("G2", "G1+"), ("G2S", "G1+"), ("G3", "B3")):
        d = U[a] - U[b]
        contrasts[f"{a}-{b}"] = {"mean": float(d.mean()), "ci95": boot_ci(d, rec_class, rng), "sd_per_recording": float(d.std(ddof=1))}
    d3 = U["G3"] - U[comparator]
    out = {"classes": classes, "events_scored": int(len(sel)), "pairs_scored": len(pf), "recordings": n_rec,
           "common_override_rate": {f"{b:g}": rate[b] for b in BETAS}, "comparator": comparator,
           "comparator_utilities_beta2": {"G1+": u1, "G2S": u2}, "gates": results, "full_grid_sensitivity": grid, "contrasts_beta2": contrasts,
           "mde_planning": {"s_d": float(d3.std(ddof=1)), "mde_R20": float(2.80 * d3.std(ddof=1) / np.sqrt(20))}}
    # placebos: permute one descriptor block across ordered pairs inside strata of the support block, refit with the full procedure
    if args.perms:
        a, b = np.arange(K * K) // K, np.arange(K * K) % K  # ordered pair p = (a, b)
        n_pair = np.bincount(ev["key"], minlength=K * K)[np.minimum(a, b) * K + np.maximum(a, b)]
        pid = ev["i"] * K + ev["j"]
        cnt = np.bincount(pid, minlength=K * K)
        rg_pair = np.where(cnt > 0, np.bincount(pid, weights=ev["phi"][:, 7], minlength=K * K) / np.maximum(cnt, 1), 1.0) >= 0.5
        strat = g.pair_strata(n_pair, rg_pair, K)
        prng = stream("placebo")
        jobs = [(blk, g.permute_within(strat, prng)) for blk in ("I", "D") for _ in range(args.perms)]

        def one(blk, donor):
            lam, Pm, ll = run_gate(ev, dI, dD, trains, tests, g.SPEC["G3"], lams, donor if blk == "I" else None,
                                   donor if blk == "D" else None)
            a = g.accept_top(g.score(Pm, PRIMARY_BETA), rate[PRIMARY_BETA])
            return blk, float(g.run_utility(ev, sel, a, PRIMARY_BETA, T).mean()), ll

        res = Parallel(n_jobs=-1)(delayed(one)(b, d) for b, d in jobs)
        u3, ll3 = results["G3"]["beta=2"]["utility"], results["G3"]["heldout_logloss"]
        out["placebos"] = {}
        for blk in ("I", "D"):
            uu = np.array([r[1] for r in res if r[0] == blk]); ll = np.array([r[2] for r in res if r[0] == blk])
            out["placebos"][f"G3pi{blk}"] = {"permutations": len(uu), "utility_mean": float(uu.mean()), "utility_sd": float(uu.std()),
                                             "utility_q05_q95": [float(np.percentile(uu, 5)), float(np.percentile(uu, 95))],
                                             "G3_minus_mean": float(u3 - uu.mean()), "share_placebos_at_least_G3": float((uu >= u3).mean()),
                                             "logloss_mean": float(ll.mean()), "G3_logloss": ll3,
                                             "share_placebos_logloss_at_most_G3": float((ll <= ll3).mean())}
    return out


out = {"protocol": "docs/protocol.md (tag protocol-v1) + Amendment 4", "tuning_budget": args.budget, "perms": args.perms, "provenance": PROV}
out[args.bench] = run(args.bench)
dest = Path(args.out or ROOT / f"results/phase5/development_{args.bench}{'' if args.budget == 'full' else '_budget25'}.json")
dest.parent.mkdir(parents=True, exist_ok=True)
dest.write_text(json.dumps(out, indent=1) + "\n")
for b in [k for k in ("chambers", "liuice") if k in out]:
    r = out[b]
    print(f"== {b}: {r['events_scored']} events, {r['pairs_scored']} pairs, r*={r['common_override_rate']}, comparator={r['comparator']}")
    for n, v in r["gates"].items():
        print(f"{n:7s} U2={v['beta=2']['utility']:+.4f} rate={v['beta=2']['override_rate']:.2f}" + (f" ll={v['heldout_logloss']:.4f}" if "heldout_logloss" in v else ""))
    for n, v in r["contrasts_beta2"].items():
        print(f"  {n:8s} {v['mean']:+.4f} {v['ci95']}")
    print("  MDE", r["mde_planning"])
    for n, v in r.get("full_grid_sensitivity", {}).items():
        print(f"  full-grid {n:5s} U2={v['utility']:+.4f} ll={v['heldout_logloss']:.4f} pen={v['penalties_class_desc_pair']}")
    for n, v in r.get("placebos", {}).items():
        print(" ", n, {k: (round(x, 4) if isinstance(x, float) else x) for k, x in v.items()})
