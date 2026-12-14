#!/usr/bin/env python3
"""Generate descriptive, numeric-group-paired protected contrasts (CPU only).

Run verify_and_summarize.py first. Requires NumPy; plots additionally use
Matplotlib. No model fitting, threshold selection or protected retuning.
"""
import csv
import itertools
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ["clean", "noise03", "drop30", "outage30", "drift"]
MODELS = ["clean", "drift", "route"]
PAIRS = [("drift", "clean"), ("route", "clean"), ("route", "drift")]
METRICS = ["final", "trajectory", "early"]
N_RESAMPLES = 20_000
SEED = 20261214

def read_csv(name):
    with (ROOT / "tables" / name).open(newline="") as handle:
        return list(csv.DictReader(handle))

def main():
    jobs = {r["task"]: r for r in read_csv("protected_jobs.csv")}
    groups = read_csv("protected_groups.csv")
    assert len(jobs) == 360 and len(groups) == 18000
    ids = list(range(451, 501))
    gindex = {g: i for i, g in enumerate(ids)}
    configs = list(itertools.product([8, 16], ["tcn", "transformer"], [11, 23, 47]))
    cindex = {c: i for i, c in enumerate(configs)}
    values = np.full((2, 5, 3, 12, 50, 3), np.nan)
    for row in groups:
        j = jobs[row["task"]]
        budget = [0, 5].index(int(j["budget"]))
        cond = CONDITIONS.index(j["condition"])
        model = MODELS.index(j["model"])
        config = cindex[(int(j["free"]), j["architecture"], int(j["seed"]))]
        group = gindex[int(row["group"])]
        assert np.isnan(values[budget, cond, model, config, group]).all()
        values[budget, cond, model, config, group] = [float(row[k]) for k in METRICS]
    assert np.isfinite(values).all()
    rng = np.random.default_rng(SEED)
    # Shared paired draws: preserve every matched architecture, training seed,
    # condition and fault within each selected numeric-group cluster.
    indices = rng.integers(0, len(ids), size=(N_RESAMPLES, len(ids)))
    rows = []
    for b, budget in enumerate([0, 5]):
        for cond in CONDITIONS + ["all"]:
            cc = range(5) if cond == "all" else [CONDITIONS.index(cond)]
            for lhs, rhs in PAIRS:
                ai, bi = MODELS.index(lhs), MODELS.index(rhs)
                a = values[b, list(cc), ai]
                d = values[b, list(cc), bi]
                delta = (a - d).mean(axis=(0, 1)) * 100
                draws = delta[indices].mean(axis=1)
                lo, hi = np.quantile(draws, [0.025, 0.975], axis=0)
                for k, metric in enumerate(METRICS):
                    rows.append(dict(budget=budget, condition=cond, lhs=lhs,
                                     rhs=rhs, metric=metric, groups=len(ids),
                                     configs=len(configs), conditions=len(list(cc)),
                                     delta_pp=float(delta[:, k].mean()),
                                     descriptive_lo_pp=float(lo[k]),
                                     descriptive_hi_pp=float(hi[k]),
                                     resamples=N_RESAMPLES, seed=SEED))
    out = ROOT / "tables" / "protected_contrasts.csv"
    with out.open("w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"PASS: {len(rows)} descriptive paired contrasts; 50 numeric groups; no protected retuning.")

if __name__ == "__main__":
    main()
