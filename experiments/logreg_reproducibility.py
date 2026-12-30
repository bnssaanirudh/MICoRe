"""Why the non-selected logistic regression differs across machines (D-078, D-079).

The strict CI rerun on Linux matched the selected boosting family but not logistic regression. This refits the same grid on one
machine in ways that leave the mathematical problem unchanged (reversed feature order, tighter solver tolerance) and records how
far the blocked macro-F1 moves. Diagnostic only: no frozen file is touched and no result uses logistic regression.

Usage: logreg_reproducibility.py
Output: results/phase3/logreg_reproducibility.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression

from micore_fuse.baselines import block_f1, crossfit
from micore_fuse.data import chambers, liuice
from micore_fuse.provenance import provenance

ROOT = Path(__file__).resolve().parents[1]
CS = (0.01, 0.1, 1, 10)
LINUX_F0 = {"chambers": 0.4875535878876748, "liuice": 0.2678262098483012}  # CI runs 52465288152 and 52466378726
VARIANTS = {"as_run": (1, 1e-4), "reversed_features": (-1, 1e-4), "tight": (1, 1e-7), "tight_reversed": (-1, 1e-7)}


def data(bench):
    splits = json.loads((ROOT / "results/protocol/splits.json").read_text())[bench]
    if bench == "chambers":
        df = chambers.standardise(chambers.load(splits["development"]), chambers.scaler_from_reference(splits["test"]))
        return df[chambers.S].to_numpy(), df["target"].to_numpy(), chambers.time_blocks(df, 5), None
    rec = splits["recordings"]
    df = pd.concat([liuice.recording_windows(r) for r in sorted(rec)], ignore_index=True)
    n = df.groupby("recording")["recording"].transform("size").to_numpy()
    return (df[liuice.feature_names(liuice.S0)].to_numpy(), df["class"].to_numpy(),
            df["recording"].map({r: v["fold"] for r, v in rec.items()}).to_numpy(), (1 / n) / (1 / n).mean())


class Model:
    """Logistic regression on training-fold standardised features when `scale` is set (as ScaledLogReg)."""

    def __init__(self, C, tol, scale):
        self.scale, self.m = scale, LogisticRegression(C=C, max_iter=20000 if tol < 1e-4 else 2000, tol=tol)

    def fit(self, X, y, sample_weight=None):
        self.mu, self.sd = (X.mean(0), X.std(0) + 1e-12) if self.scale else (0.0, 1.0)
        self.m.fit((X - self.mu) / self.sd, y, sample_weight=sample_weight)
        self.classes_ = self.m.classes_
        return self

    def predict_proba(self, X):
        return self.m.predict_proba((X - self.mu) / self.sd)


def score(X, y, blocks, w, C, order, tol):
    classes, P = crossfit(lambda: Model(C, tol, w is not None), X[:, ::order], y, blocks, w)
    return block_f1(y, classes[P.argmax(1)], blocks)


def main():
    out = {"provenance": provenance("chambers_lt_interventions_standard_v1", "chambers_ground_truth", "liuice_trainingdata_2027"),
           "variants": {k: {"feature_order": o, "tol": t} for k, (o, t) in VARIANTS.items()}}
    for bench in ("chambers", "liuice"):
        X, y, blocks, w = data(bench)
        audit = json.loads((ROOT / f"results/phase3/{bench}_audit.json").read_text())
        jobs = [(v, C) for v in VARIANTS for C in CS]
        f1 = Parallel(n_jobs=4)(delayed(score)(X, y, blocks, w, C, *VARIANTS[v]) for v, C in jobs)
        res = {v: {f"C={C}": s for (vv, C), s in zip(jobs, f1) if vv == v} for v in VARIANTS}
        frozen = audit["families"]["logreg"]["f0_macro_f1"]
        out[bench] = {"frozen_f0_macro_f1": frozen, "linux_ci_f0_macro_f1": LINUX_F0[bench], "f0_macro_f1": res,
                      "best": {v: max(r.values()) for v, r in res.items()}, "primary_family": audit["primary_family"]}
        print(bench, "frozen", frozen, "linux", LINUX_F0[bench], json.dumps(res, indent=1))
    (ROOT / "results/phase3/logreg_reproducibility.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
