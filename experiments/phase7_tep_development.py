"""Phase 7, step 1: Tennessee Eastman development run (docs/protocol.md Amendment 10, D-043).

Training files, simulationRun 1-50 of the 18 classes only; the testing files are never opened. Cross-fitted f0 (S) and f1
(S + analysers G), disagreement events, support audit (m_min = 20 events from >= 2 runs), 5 pair folds stratified by support
quartile, gates B0-B3, G0, G1, G1+, G2 and the Oracle tuned on the full 125-triple grid with held-out pairs, common override
rate r* from B3, comparator G1+, and the development MDE of T1 (G2 - G1+) for R = 1,800 test runs.
Output: results/phase7/tep_development.json (frozen inputs of the calibration/test run).
"""
import json
from pathlib import Path

import numpy as np

from micore_fuse import gates as g
from micore_fuse.data import tep
from micore_fuse.data.liuice import feature_names
from micore_fuse.descriptors import statistical_tables
from micore_fuse.pipeline import tep_oof
from micore_fuse.provenance import provenance
from micore_fuse.splits import pair_folds

ROOT = Path(__file__).resolve().parents[1]
BETAS, PRIMARY_BETA, M_MIN, R_TEST = (1.0, 2.0, 5.0), 2.0, 20, 1800
GATES = ("G0", "G1", "G1+", "G2")  # no structural block on TEP (Amendment 10)


def reliability(Gx, split):
    """1 where every G value lies inside the 0.5-99.5 percentile range of the rows outside its own split (label-free)."""
    rg = np.zeros(len(Gx))
    for s in np.unique(split):
        lo, hi = np.percentile(Gx[split != s], [0.5, 99.5], axis=0)
        rg[split == s] = ((Gx[split == s] >= lo) & (Gx[split == s] <= hi)).all(1)
    return rg


def audit(ev, K):
    """Eligible unordered pairs: at least M_MIN events of either direction from at least 2 runs."""
    out = {}
    for a in range(K):
        for b in range(a + 1, K):
            m = ev["key"] == a * K + b
            out[(a, b)] = (int(m.sum()), int(len(np.unique(ev["rec"][m]))))
    return out


def support_quartiles(counts):
    q = np.quantile(list(counts.values()), [0.25, 0.5, 0.75])
    return {p: int(np.searchsorted(q, n, side="right")) for p, n in counts.items()}


def main():
    prov = provenance("tep_rieth2017")
    o = tep_oof()
    df, split, fam = o["df"], o["split"], o["families"][o["primary"]]
    classes = [int(c) for c in fam["classes"]]
    K, y = len(classes), np.searchsorted(fam["classes"], o["y"])
    runs, rec = np.unique(df["run"].to_numpy(), return_inverse=True)
    T = {r: int((rec == r).sum()) for r in range(len(runs))}
    XS, XG = df[feature_names(tep.S)].to_numpy(), df[feature_names(tep.G)].to_numpy()
    ev = g.make_events(fam["P0"], fam["P1"], y, rec, split, o["w"], reliability(XG, split))
    sup = audit(ev, K)
    eligible = {p: n for p, (n, nr) in sup.items() if n >= M_MIN and nr >= 2}
    pf = pair_folds(support_quartiles(eligible))
    ef = np.array([pf.get((min(a, b), max(a, b)), -1) for a, b in zip(ev["i"], ev["j"])])
    tests = [np.flatnonzero(ef == f) for f in range(5)]
    trains = [np.flatnonzero(ef != f) for f in range(5)]
    sel = np.concatenate(tests)
    dI = np.zeros((K, K, 2))  # unused by every fitted gate (no structural block)
    dD = statistical_tables(XS, np.hstack([XS, XG]), y, K, split)
    full = [(a, b, c) for a in g.GRID for b in g.GRID for c in g.GRID]
    sub = {k: v[sel] if isinstance(v, np.ndarray) and len(v) == len(ev["i"]) else v for k, v in ev.items()}
    P = lambda c: ev["phi"][sel][:, c]
    b3 = {b: P(3) - b * P(2) for b in BETAS}
    rate = {b: g.best_rate(b3[b], g.utility(sub, b)) for b in BETAS}
    acc = {"B0": {b: np.zeros(len(sel), bool) for b in BETAS}, "B1": {b: np.ones(len(sel), bool) for b in BETAS},
           "Oracle": {b: sub["o"] == 1 for b in BETAS}, "B3": {b: g.accept_top(b3[b], rate[b]) for b in BETAS},
           "B2": {b: g.accept_top(P(5), rate[b]) for b in BETAS}}
    lams, lls = {}, {}
    for name in GATES:
        fbs = [g.fold_blocks(ev, tr, te, dI, dD) for tr, te in zip(trains, tests)]
        lam, Ps, ll = g.tune(fbs, ev, tests, g.SPEC[name], full, jobs=1)  # sequential: loky workers hung twice on this 8 GB machine
        lams[name], lls[name] = list(lam), ll
        acc[name] = {b: g.accept_top(g.score(np.vstack(Ps), b), rate[b]) for b in BETAS}
    gates = {}
    for name, a in acc.items():
        gates[name] = {f"beta={b:g}": {"utility": float(g.run_utility(ev, sel, a[b], b, T).mean()), "override_rate": float(a[b].mean()),
                                       "corrections_accepted": int(((sub["o"] == 1) & a[b]).sum()),
                                       "flips_accepted": int(((sub["o"] == 2) & a[b]).sum())} for b in BETAS}
        gates[name]["per_run_utility_beta2"] = g.run_utility(ev, sel, a[PRIMARY_BETA], PRIMARY_BETA, T).tolist()
        if name in lams:
            gates[name].update(penalties_class_desc_pair=lams[name], heldout_logloss=lls[name])
    d = np.array(gates["G2"]["per_run_utility_beta2"]) - np.array(gates["G1+"]["per_run_utility_beta2"])
    out = {"protocol": "docs/protocol.md Amendment 10 (D-043)", "provenance": prov, "classes": classes,
           "primary_family": o["primary"], "f0": fam["f0"], "f1": fam["f1"], "f0_macro_f1": fam["f0_macro_f1"],
           "f1_macro_f1": fam["f1_macro_f1"], "disagreement_rate": fam["disagreement_rate"],
           "runs": len(runs), "windows": len(df), "events": len(ev["i"]), "events_scored": int(len(sel)),
           "pairs": {"total": len(sup), "eligible": len(eligible)},
           "pair_folds": [[classes[a], classes[b], f] for (a, b), f in sorted(pf.items())],
           "common_override_rate": {f"{b:g}": rate[b] for b in BETAS}, "comparator": "G1+", "gates": gates,
           "T1_development": {"mean": float(d.mean()), "s_d": float(d.std(ddof=1)),
                              "mde_R1800": float(2.80 * d.std(ddof=1) / np.sqrt(R_TEST))}}
    dest = ROOT / "results/phase7/tep_development.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1) + "\n")
    print(f"family {o['primary']} f0 {fam['f0_macro_f1']:.3f} f1 {fam['f1_macro_f1']:.3f}; {len(ev['i'])} events, "
          f"{len(eligible)}/{len(sup)} eligible pairs; r* {rate}")
    for n in ("B0", "B1", "B3", "G1+", "G2", "Oracle"):
        print(f"{n:7s} U(beta=2) {gates[n]['beta=2']['utility']:+.4f}")
    print("T1 dev", out["T1_development"])


if __name__ == "__main__":
    main()
