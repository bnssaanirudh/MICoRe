"""Phase 6 (task 6.2): Chambers learning curve for H2 (vanishing gain), protocol Amendment 7 (D-037).

For each eligible pair p, the gate is trained without p (both directions) and with only k of the development pairs that share
a class with p (k = 0, 1, 2, all; 5 random draws for k = 1, 2, stream `learning_curve`), then scores p's test events. Frozen
development penalties; r* applied to the pooled scores of all pairs. H2: (G3 - C*) at k = 0 minus (G3 - C*) at k = all > 0.
Output: results/phase6/learning_curve_chambers.json
"""
import json
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from micore_fuse import gates as g
from micore_fuse.provenance import provenance
from micore_fuse.splits import stream
from micore_fuse.stats import cluster_boot, two_sided_p
from phase6_test import COMPARATOR, LAM, PRIMARY_BETA, RATE, build

ROOT = Path(__file__).resolve().parents[1]
LEVELS, DRAWS, GATES = ("0", "1", "2", "all"), 5, ("G3", COMPARATOR, "G2S")


def main():
    st = build()
    ev, sel, K, train = st["ev"], st["sel"], len(st["classes"]), st["train"]
    dev_key, sel_key = ev["key"][train], ev["key"][sel]
    dev_pairs = np.unique(dev_key)
    rng, jobs = stream("learning_curve"), []
    for a, b in sorted(st["pf"]):
        pk = a * K + b
        te = np.flatnonzero(sel_key == pk)  # positions inside sel
        if not len(te):
            continue
        share = [int(q) for q in dev_pairs if q != pk and {q // K, q % K} & {a, b}]
        for k in LEVELS:
            for d in range(1 if k in ("0", "all") else DRAWS):
                keep = share if k == "all" else [int(x) for x in rng.choice(share, min(int(k), len(share)), replace=False)]
                drop = (set(share) - set(keep)) | {pk}
                jobs.append((pk, k, d, len(share), train[~np.isin(dev_key, list(drop))], te))

    def fit(job):
        pk, k, d, n_share, tr, te = job
        fb = g.fold_blocks(ev, tr, sel[te], st["dI"], st["dD"])
        return {gate: g.score(g.fit_predict(fb, g.SPEC[gate], LAM[gate]), PRIMARY_BETA) for gate in GATES}

    fits = Parallel(n_jobs=-1)(delayed(fit)(j) for j in jobs)
    U, n_share = {}, {}
    for k in LEVELS:
        for gate in GATES:
            per_draw = []
            for d in range(DRAWS):
                s = np.full(len(sel), np.nan)
                for (pk, kk, dd, ns, _, te), f in zip(jobs, fits):
                    if kk == k and dd == (d if k in ("1", "2") else 0):
                        s[te] = f[gate]
                        n_share[pk] = ns
                m = ~np.isnan(s)
                a = np.zeros(len(sel), bool)
                a[np.flatnonzero(m)] = g.accept_top(s[m], RATE[PRIMARY_BETA])
                per_draw.append(g.run_utility(ev, sel, a, PRIMARY_BETA, st["T"]))
            U[(k, gate)] = np.mean(per_draw, axis=0)
    rng_b = stream("bootstrap")

    def ci(d):
        dist = cluster_boot(d, st["rec_class"], rng_b)
        return {"mean": float(d.mean()), "ci95": [float(np.percentile(dist, 2.5)), float(np.percentile(dist, 97.5))],
                "p_bootstrap_two_sided": two_sided_p(dist)}

    out = {"levels": {}, "pairs": len(n_share), "fits": len(jobs), "sharing_pairs_per_pair": sorted(n_share.values())}
    for k in LEVELS:
        out["levels"][k] = {"utility": {gate: float(U[(k, gate)].mean()) for gate in GATES},
                            f"G3-{COMPARATOR}": ci(U[(k, "G3")] - U[(k, COMPARATOR)]), "G3-G2S": ci(U[(k, "G3")] - U[(k, "G2S")]),
                            "per_recording_utility": {gate: U[(k, gate)].tolist() for gate in GATES}}
    h2 = (U[("0", "G3")] - U[("0", COMPARATOR)]) - (U[("all", "G3")] - U[("all", COMPARATOR)])
    out["H2"] = ci(h2)
    out["H2"]["supported"] = bool(out["H2"]["ci95"][0] > 0)
    res = {"protocol": "docs/protocol.md + Amendment 7", "provenance": provenance("chambers_lt_interventions_standard_v1", "chambers_ground_truth"),
           "learning_curve_chambers": out}
    (ROOT / "results/phase6/learning_curve_chambers.json").write_text(json.dumps(res, indent=1) + "\n")
    for k in LEVELS:
        v = out["levels"][k]
        c = v[f"G3-{COMPARATOR}"]
        print(f"k={k:3s} " + " ".join(f"{gt}={u:+.4f}" for gt, u in v["utility"].items()) + f"  G3-C* {c['mean']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}]")
    print("H2", out["H2"])


if __name__ == "__main__":
    main()
