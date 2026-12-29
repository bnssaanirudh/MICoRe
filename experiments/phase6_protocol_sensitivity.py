"""Post hoc sensitivity of Study A to two protocol points the frozen held-out run did not apply (D-069, D-079).

The primary run (phase6_heldout.py) scored every development-eligible pair and accepted the top r* of the test batch. The protocol
asks for a test-pair floor (10 test events from 2 recordings, section 1) and a threshold fixed on development scores (section 5).
Nothing is tuned: penalties, r* and the comparator are the frozen phase 5 values. Written after the test results were known, so it
describes how much the deviations matter and does not replace the primary analysis. Variants:
  as_run              reproduces results/phase6/test_chambers_heldout.json (asserted)
  floor               r* applied to the events above the floor, the rest never overridden (the tep_test.py convention)
  dev_threshold       accept score >= the development score at rank r*
  floor_dev_threshold both, the closest to the protocol text

Usage: phase6_protocol_sensitivity.py
Output: results/phase6/protocol_sensitivity_chambers.json
"""
import json
from pathlib import Path

import numpy as np

from micore_fuse import gates as g
from micore_fuse.descriptors import statistical_tables
from micore_fuse.pipeline import chambers_test_oof
from micore_fuse.provenance import provenance
from micore_fuse.splits import stream

ROOT = Path(__file__).resolve().parents[1]
FLOOR = (10, 2)  # test events, recordings
GATES = ("G1+", "G2S", "G3")


def above_floor(key, rec, floor=FLOOR):
    """Events whose pair has at least floor[0] events from at least floor[1] recordings."""
    ok = np.zeros(len(key), bool)
    for k in np.unique(key):
        m = key == k
        ok[m] = m.sum() >= floor[0] and len(np.unique(rec[m])) >= floor[1]
    return ok


def dev_threshold(s, rate):
    """Score of the last event accepted at `rate` on development data."""
    return float(np.sort(s)[::-1][int(round(rate * len(s))) - 1])


def main():
    # imported here: these modules check the raw-data manifests on import, which the unit test must not need
    import phase6_test
    from phase6_heldout import ci, heldout_predict
    from phase6_test import COMPARATOR, LAM, PRIMARY_BETA, RATE, build
    prov = provenance("chambers_lt_interventions_standard_v1", "chambers_ground_truth", "liuice_trainingdata_2027")
    frozen = json.loads((ROOT / "results/phase6/test_chambers_heldout.json").read_text())["chambers_test_heldout"]
    dev_frozen = json.loads((ROOT / "results/phase5/development_chambers.json").read_text())["chambers"]["gates"]
    fitted = chambers_test_oof()
    phase6_test.chambers_test_oof = lambda: fitted  # build() would otherwise fit the same classifiers a second time
    st, o = build(), fitted["dev"]
    ev, sel, T, K, b, rate = st["ev"], st["sel"], st["T"], len(st["classes"]), PRIMARY_BETA, RATE[PRIMARY_BETA]
    key, rec, out_ = ev["key"][sel], ev["rec"][sel], ev["o"][sel]
    test_fold = np.array([st["pf"][(k // K, k % K)] for k in key])
    b3 = lambda phi: phi[:, 3] - b * phi[:, 2]
    scores = {"B3": b3(ev["phi"][sel])} | {n: g.score(heldout_predict(st, test_fold, g.SPEC[n], LAM[n]), b) for n in GATES}

    # development held-out scores exactly as phase 5 (split-wise statistical tables)
    evd, tests, trains = st["ev_dev"], st["dev_tests"], st["dev_trains"]
    y = np.searchsorted(st["classes"], o["y"])
    # phase 5 used the split-wise reliability flag, build() uses one range for all rows
    Gx = o["df"][o["G"]].to_numpy()
    rg = np.zeros(len(Gx))
    for s in np.unique(o["split"]):
        lo, hi = np.percentile(Gx[o["split"] != s], [0.5, 99.5], axis=0)
        rg[o["split"] == s] = ((Gx[o["split"] == s] >= lo) & (Gx[o["split"] == s] <= hi)).all(1)
    evd = evd | {"phi": np.column_stack([evd["phi"][:, :-1], rg[evd["row"]]])}
    dD = statistical_tables(o["df"][o["S"]].to_numpy(), o["df"][o["S"] + o["G"]].to_numpy(), y, K, o["split"])
    dsel = np.concatenate(tests)
    blocks = [g.fold_blocks(evd, tr, te, st["dI"], dD) for tr, te in zip(trains, tests)]
    dev_scores = {"B3": b3(evd["phi"][dsel])} | {
        n: g.score(np.vstack([g.fit_predict(fb, g.SPEC[n], LAM[n]) for fb in blocks]), b) for n in GATES}
    Td = {r: int((np.unique(o["df"]["recording"], return_inverse=True)[1] == r).sum()) for r in range(o["df"]["recording"].nunique())}
    for n, s in dev_scores.items():
        got = g.run_utility(evd, dsel, g.accept_top(s, rate), b, Td).mean()
        assert abs(got - dev_frozen[n]["beta=2"]["utility"]) < 1e-9, (n, got)
    thr = {n: dev_threshold(s, rate) for n, s in dev_scores.items()}

    ok, every = above_floor(key, rec), np.ones(len(sel), bool)

    def ranked(s, m):
        a = np.zeros(len(s), bool)
        a[m] = g.accept_top(s[m], rate)
        return a

    variants = {"as_run": (every, lambda s, n: ranked(s, every)), "floor": (ok, lambda s, n: ranked(s, ok)),
                "dev_threshold": (every, lambda s, n: s >= thr[n]), "floor_dev_threshold": (ok, lambda s, n: ok & (s >= thr[n]))}
    res = {}
    for v, (m, rule) in variants.items():
        acc = {"B1": m.copy()} | {n: rule(s, n) for n, s in scores.items()}
        U = {n: g.run_utility(ev, sel, a, b, T) for n, a in acc.items()}
        flips = {n: np.array([(a & (out_ == 2) & (rec == r)).sum() for r in sorted(T)]) for n, a in acc.items()}
        rng = stream("bootstrap")
        ci(U["G3"] - U[COMPARATOR], st, rng)  # phase6_heldout.py draws this contrast twice and keeps the second
        res[v] = {"events": int(m.sum()), "pairs": int(len(np.unique(key[m]))),
                  "gates": {n: {"utility": float(U[n].mean()), "override_rate": float(a[m].mean()),
                                "corrections_accepted": int((a & (out_ == 1)).sum()), "flips_accepted": int(flips[n].sum()),
                                "recordings_with_a_flip": int((flips[n] > 0).sum())} for n, a in acc.items()},
                  "contrasts": {f"G3-{n}": ci(U["G3"] - U[n], st, rng) for n in (COMPARATOR, "G2S", "B3", "B1")}}
    for n, r in res["as_run"]["gates"].items():
        assert abs(r["utility"] - frozen["gates"][n]["beta=2"]["utility"]) < 1e-12, n
    assert np.allclose(res["as_run"]["contrasts"][f"G3-{COMPARATOR}"]["ci95"], frozen["primary_endpoint"]["ci95"], atol=1e-12)
    out = {"status": "post hoc sensitivity, written after the test results were known; the primary analysis is unchanged (D-079)",
           "provenance": prov, "beta": b, "override_rate": rate, "floor": {"events": FLOOR[0], "recordings": FLOOR[1]},
           "development_thresholds": thr, "comparator": COMPARATOR, "variants": res}
    (ROOT / "results/phase6/protocol_sensitivity_chambers.json").write_text(json.dumps(out, indent=1) + "\n")
    for v, r in res.items():
        c = r["contrasts"][f"G3-{COMPARATOR}"]
        print(f"{v:20s} {r['events']} events, {r['pairs']} pairs; G3-{COMPARATOR} {c['mean']:+.5f} [{c['ci95'][0]:+.5f}, {c['ci95'][1]:+.5f}] | " +
              "; ".join(f"{n} U {x['utility']:.4f} rate {x['override_rate']:.2f} harm {x['recordings_with_a_flip']}/20" for n, x in r["gates"].items()))


if __name__ == "__main__":
    main()
