"""Phase 6 (task 6.5): H5 robustness on LiU-ICE (exploratory), protocol section 3 shift studies and Amendment 8 (D-038).

magnitude: train on fault magnitudes 0.90, 0.95, 1.05, 1.10 (both cycles) plus all nominal and leak recordings; test on 0.85 and 1.15.
cycle: train on WLTP, test on FTP-75.
f0/f1: family and hyperparameters chosen by grouped CV over the training recordings (locked LiU-ICE folds restricted to them), which
also gives the out-of-fold training events; the chosen models are refitted on all training recordings to predict the test recordings.
Gates G3 and C* (= G2S, development rule) use the frozen LiU-ICE development penalties, are scored with the pair fold held out
(the 5 development pair folds over the 10 class pairs), and accept at the frozen development override rate r*.
delta_hat = (in-distribution G3 - C*, phase 5) - (shifted G3 - C*); pass if delta_hat <= 0.02.
Output: results/phase6/h5_liuice.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from micore_fuse import gates as g
from micore_fuse.baselines import FAMILIES_SCALED
from micore_fuse.data import liuice as li
from micore_fuse.descriptors import kl_tables, standardise_table, structural_table_liuice
from micore_fuse.pipeline import _fit_families
from micore_fuse.provenance import provenance
from micore_fuse.splits import liuice_class, pair_folds, stream
from micore_fuse.stats import cluster_boot

ROOT = Path(__file__).resolve().parents[1]
PROV = provenance("liuice_trainingdata_2027")
DEV = json.loads((ROOT / "results/phase5/development_liuice.json").read_text())["liuice"]
C, BETA, DELTA = DEV["comparator"], 2.0, 0.02
RATE = DEV["common_override_rate"]["2"]
LAM = {n: tuple(DEV["gates"][n]["penalties_class_desc_pair"]) for n in ("G3", C)}
REC = json.loads((ROOT / "results/protocol/splits.json").read_text())["liuice"]["recordings"]


def magnitude(r):
    return r.rsplit("_", 1)[1] if "_f_" in r and r.split("_f_")[1][:3] in ("pic", "pim", "waf") else None


STUDIES = {
    "magnitude": lambda r: magnitude(r) in ("085", "115"),
    "cycle": lambda r: r.startswith("ftp75city2"),
}


def weights(df):
    n = df.groupby("recording")["recording"].transform("size").to_numpy()
    return (1 / n) / (1 / n).mean()


def rel(Gx, lo, hi):
    return ((Gx >= lo) & (Gx <= hi)).all(1)


def prepare(is_test):
    """Classifiers, events and held-out-pair gate scores of one shift study, before any acceptance rule."""
    tr_recs = sorted(r for r in REC if not is_test(r))
    te_recs = sorted(r for r in REC if is_test(r))
    df = pd.concat([li.recording_windows(r) for r in tr_recs], ignore_index=True)
    dft = pd.concat([li.recording_windows(r) for r in te_recs], ignore_index=True)
    S, SG = li.feature_names(li.S0), li.feature_names(li.S0 + li.G)
    split = df["recording"].map({r: REC[r]["fold"] for r in tr_recs}).to_numpy()
    y, w = df["class"].to_numpy(), weights(df)
    fams, primary = _fit_families(df[S].to_numpy(), df[SG].to_numpy(), y, split, w, FAMILIES_SCALED)
    fam = fams[primary]
    classes = list(fam["classes"])
    assert classes == DEV["classes"]
    K = len(classes)
    make = dict(FAMILIES_SCALED[primary])
    m0 = make[fam["f0"]]().fit(df[S].to_numpy(), y, sample_weight=w)
    m1 = make[fam["f1"]]().fit(df[SG].to_numpy(), y, sample_weight=w)
    assert list(m0.classes_) == classes == list(m1.classes_)
    P0t, P1t = m0.predict_proba(dft[S].to_numpy()), m1.predict_proba(dft[SG].to_numpy())
    Gx, Gt = df[li.feature_names(li.G)].to_numpy(), dft[li.feature_names(li.G)].to_numpy()
    lo, hi = np.percentile(Gx, [0.5, 99.5], axis=0)
    yi, yti = np.searchsorted(classes, y), np.searchsorted(classes, dft["class"].to_numpy())
    rec_tr = np.unique(df["recording"], return_inverse=True)[1]
    te_names, rec_te = np.unique(dft["recording"], return_inverse=True)
    n_tr = rec_tr.max() + 1
    ev_tr = g.make_events(fam["P0"], fam["P1"], yi, rec_tr, split, w, rel(Gx, lo, hi))
    ev_te = g.make_events(P0t, P1t, yti, rec_te + n_tr, np.zeros(len(yti), int), weights(dft), rel(Gt, lo, hi))
    ev = {k: np.concatenate([ev_tr[k], ev_te[k]]) for k in ev_tr if k != "K"}
    ev["K"], ev["split"] = K, np.zeros(len(ev["i"]), int)
    n_ev = len(ev_tr["i"])
    dI = structural_table_liuice(classes)
    dD = standardise_table(np.log1p(kl_tables(df[S].to_numpy(), df[SG].to_numpy(), yi, K, np.ones(len(yi), bool))))[None]
    pairs = [(a, b) for a in range(K) for b in range(a + 1, K)]
    pf = pair_folds({p: "nominal" if "nominal" in (classes[p[0]], classes[p[1]]) else "fault" for p in pairs})  # = development folds
    fold = np.array([pf[(min(a, b), max(a, b))] for a, b in zip(ev["i"], ev["j"])])
    sel = np.arange(n_ev, len(ev["i"]))
    T = {int(r) + n_tr: int((rec_te == r).sum()) for r in range(len(te_names))}
    scores = {}
    for name in (C, "G3"):
        P = np.zeros((len(sel), 3))
        for f in sorted(set(pf.values())):
            tr, m = np.flatnonzero(fold[:n_ev] != f), fold[sel] == f
            if m.any():
                P[m] = g.fit_predict(g.fold_blocks(ev, tr, sel[m], dI, dD), g.SPEC[name], LAM[name])
        scores[name] = g.score(P, BETA)
    strat = np.searchsorted(classes, [liuice_class(r) for r in te_names])
    return {"ev": ev, "sel": sel, "T": T, "scores": scores, "strat": strat, "te_names": te_names, "train_recordings": len(tr_recs),
            "primary": primary, "labels": [fam["f0"], fam["f1"]], "classes": classes, "P0": P0t, "P1": P1t, "y": yti}


def study(is_test):
    s = prepare(is_test)
    ev, sel, T, te_names, strat = s["ev"], s["sel"], s["T"], s["te_names"], s["strat"]
    U = {n: g.run_utility(ev, sel, g.accept_top(x, RATE), BETA, T) for n, x in s["scores"].items()}
    d = U["G3"] - U[C]
    dist = cluster_boot(d, strat, stream("bootstrap"))
    in_dist = DEV["contrasts_beta2"][f"G3-{C}"]["mean"]
    return {"train_recordings": s["train_recordings"], "test_recordings": te_names.tolist(), "primary_family": s["primary"],
            "f0_f1_labels": s["labels"], "test_events": int(len(sel)),
            "utility": {n: float(u.mean()) for n, u in U.items()}, "shifted_G3_minus_C": float(d.mean()),
            "shifted_ci95": [float(np.percentile(dist, 2.5)), float(np.percentile(dist, 97.5))],
            "in_distribution_G3_minus_C": in_dist, "delta_hat": float(in_dist - d.mean()), "pass": bool(in_dist - d.mean() <= DELTA),
            "per_recording_utility": {n: u.tolist() for n, u in U.items()}}


if __name__ == "__main__":
    out = {"protocol": "docs/protocol.md section 3 + Amendment 8", "provenance": PROV, "comparator": C, "rate": RATE, "delta": DELTA,
           "studies": {name: study(f) for name, f in STUDIES.items()}}
    (ROOT / "results/phase6/h5_liuice.json").write_text(json.dumps(out, indent=1) + "\n")
    for n, s in out["studies"].items():
        print(n, {k: s[k] for k in ("utility", "shifted_G3_minus_C", "shifted_ci95", "in_distribution_G3_minus_C", "delta_hat", "pass")})
