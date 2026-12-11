"""Phase 6 (task 6.1), primary endpoint as pre-registered: held-out-pair utility on the Chambers test recordings (D-036).

Protocol section 4: each event is scored by the gate trained with its pair's fold held out (both directions). For pair fold f,
every gate is fitted on the development events outside fold f, with the penalties frozen in results/phase5/development_chambers.json,
and scores the test events of the fold-f pairs. r* and C* are the frozen development values; the MDE uses the development s_d
(protocol section 6). Placebos retune on the development pair folds under the permuted block, as in development, then score each
test fold with the fold held out. experiments/phase6_test.py (all pairs in training) is the in-distribution secondary endpoint.

Usage: phase6_heldout.py [--perms 25]
Output: results/phase6/test_chambers_heldout.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from micore_fuse import gates as g
from micore_fuse.provenance import provenance
from micore_fuse.splits import stream
from micore_fuse.stats import cluster_boot, holm, two_sided_p
from phase6_test import BETAS, COMPARATOR, DEV, FULL_GRID, LAM, PRIMARY_BETA, RATE, build, evaluate

ROOT = Path(__file__).resolve().parents[1]


def heldout_predict(st, test_fold, spec, lam, donor_I=None, donor_D=None):
    """Outcome probabilities for the scored test events, each from the gate fitted without its pair's fold."""
    ev, sel = st["ev"], st["sel"]
    P = np.zeros((len(sel), 3))
    for f, tr in enumerate(st["dev_trains"]):
        m = test_fold == f
        fb = g.fold_blocks(ev, tr, sel[m], st["dI"], st["dD"], donor_I, donor_D)
        P[m] = g.fit_predict(fb, spec, lam)
    return P


def ci(d, st, rng):
    dist = cluster_boot(d, st["rec_class"], rng)
    return {"mean": float(d.mean()), "ci95": [float(np.percentile(dist, 2.5)), float(np.percentile(dist, 97.5))],
            "sd_per_recording": float(d.std(ddof=1)), "p_bootstrap_two_sided": two_sided_p(dist)}


def run():
    st = build()
    ev, sel, T, K = st["ev"], st["sel"], st["T"], len(st["classes"])
    key = np.minimum(ev["i"][sel], ev["j"][sel]) * K + np.maximum(ev["i"][sel], ev["j"][sel])
    test_fold = np.array([st["pf"][(k // K, k % K)] for k in key])
    assert sorted(set(test_fold)) == list(range(len(st["dev_trains"])))
    P = lambda c: ev["phi"][sel][:, c]
    results = {"B0": evaluate(st, {b: np.zeros(len(sel), bool) for b in BETAS}, "B0"),
               "B1": evaluate(st, {b: np.ones(len(sel), bool) for b in BETAS}, "B1"),
               "Oracle": evaluate(st, {b: ev["o"][sel] == 1 for b in BETAS}, "Oracle"),
               "B3": evaluate(st, {b: g.accept_top(P(3) - b * P(2), RATE[b]) for b in BETAS}, "B3"),
               "B2": evaluate(st, {b: g.accept_top(P(5), RATE[b]) for b in BETAS}, "B2")}
    for name, lam in LAM.items():
        Pm = heldout_predict(st, test_fold, g.SPEC[name], lam)
        results[name] = evaluate(st, {b: g.accept_top(g.score(Pm, b), RATE[b]) for b in BETAS}, name,
                                 {"penalties_class_desc_pair": list(lam)})
    U = {n: np.array(v["per_recording_utility"]) for n, v in results.items()}
    rng = stream("bootstrap")
    contrasts = {f"{a}-{b}": ci(U[a] - U[b], st, rng) for a, b in
                 (("G3", COMPARATOR), ("G3", "G1+"), ("G3", "G2S"), ("G3", "G2"), ("G2", "G1+"), ("G2S", "G1+"), ("G3", "B3"))}
    mde = DEV["mde_planning"]["mde_R20"]
    prim = contrasts[f"G3-{COMPARATOR}"]
    out = {"estimand": "held-out-pair utility on the 20 test recordings (protocol sections 4 and 6)", "events_scored": int(len(sel)),
           "pairs_scored": st["pf_count"], "recordings": len(st["rec_names"]), "comparator": COMPARATOR,
           "common_override_rate": DEV["common_override_rate"], "gates": results, "contrasts_beta2": contrasts,
           "primary_endpoint": {"contrast": f"G3-{COMPARATOR}", "mean": prim["mean"], "ci95": prim["ci95"], "mde_development": mde,
                                "supported": bool(mde <= 0.02 and (prim["ci95"][0] > 0 or prim["ci95"][1] < 0) and prim["mean"] > 0)}}
    fam1 = ["G3-G1+", "G3-G2S"]
    out["holm_adjusted_p"] = dict(zip(fam1, holm([contrasts[n]["p_bootstrap_two_sided"] for n in fam1])))
    if args.perms:
        evd = st["ev_dev"]
        a_idx, b_idx = np.divmod(np.arange(K * K), K)
        n_pair = np.bincount(evd["key"], minlength=K * K)[np.minimum(a_idx, b_idx) * K + np.maximum(a_idx, b_idx)]
        pid = evd["i"] * K + evd["j"]
        cnt = np.bincount(pid, minlength=K * K)
        rg_pair = np.where(cnt > 0, np.bincount(pid, weights=evd["phi"][:, 7], minlength=K * K) / np.maximum(cnt, 1), 1.0) >= 0.5
        strat, prng = g.pair_strata(n_pair, rg_pair, K), stream("placebo")
        jobs = [(blk, g.permute_within(strat, prng)) for blk in ("I", "D") for _ in range(args.perms)]

        def one(blk, donor):
            dI_, dD_ = (donor, None) if blk == "I" else (None, donor)
            fbs = [g.fold_blocks(ev, tr, te, st["dI"], st["dD"], dI_, dD_) for tr, te in zip(st["dev_trains"], st["dev_tests"])]
            lam = g.tune(fbs, ev, st["dev_tests"], g.SPEC["G3"], FULL_GRID, jobs=1)[0]
            Pm = heldout_predict(st, test_fold, g.SPEC["G3"], lam, dI_, dD_)
            a = g.accept_top(g.score(Pm, PRIMARY_BETA), RATE[PRIMARY_BETA])
            return blk, g.run_utility(ev, sel, a, PRIMARY_BETA, T), list(lam)

        res = Parallel(n_jobs=-1)(delayed(one)(b, d) for b, d in jobs)
        out["placebos"], fam2 = {}, []
        for blk in ("I", "D"):
            Urs = np.array([r[1] for r in res if r[0] == blk])
            means = Urs.mean(1)
            out["placebos"][f"G3pi{blk}"] = {"permutations": len(means), "utility_mean": float(means.mean()),
                                            "share_placebos_at_least_G3": float((means >= U["G3"].mean()).mean()),
                                            "penalties": [r[2] for r in res if r[0] == blk],
                                            "per_permutation_per_recording_utility": Urs.tolist()}
            contrasts[f"G3-G3pi{blk}"] = ci(U["G3"] - Urs.mean(0), st, rng)
            fam2.append(f"G3-G3pi{blk}")
        out["holm_adjusted_p"].update(zip(fam2, holm([contrasts[n]["p_bootstrap_two_sided"] for n in fam2])))
    return out


if __name__ == "__main__":  # importable: phase6_harm.py uses heldout_predict
    ap = argparse.ArgumentParser()
    ap.add_argument("--perms", type=int, default=25)
    args = ap.parse_args()
    out = {"protocol": "docs/protocol.md (tag protocol-v1) + Amendments 4-6", "perms": args.perms,
           "provenance": provenance("chambers_lt_interventions_standard_v1", "chambers_ground_truth"), "chambers_test_heldout": run()}
    dest = ROOT / "results/phase6/test_chambers_heldout.json"
    dest.write_text(json.dumps(out, indent=1) + "\n")
    r = out["chambers_test_heldout"]
    print(f"== held-out pairs: {r['events_scored']} events, {r['pairs_scored']} pairs, comparator {r['comparator']}")
    for n, v in r["gates"].items():
        print(f"{n:7s} U2={v['beta=2']['utility']:+.4f}")
    for n, v in r["contrasts_beta2"].items():
        print(f"  {n:9s} {v['mean']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] p={v['p_bootstrap_two_sided']:.3f}")
    print("  Holm:", {k: round(v, 3) for k, v in r["holm_adjusted_p"].items()}, "| primary supported:", r["primary_endpoint"]["supported"])
