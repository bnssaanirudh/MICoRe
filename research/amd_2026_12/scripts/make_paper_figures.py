#!/usr/bin/env python3
"""Produce vector figures from the verified protected tables; CPU only."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
LABELS = {"clean": "Clean model", "drift": "Drift-trained", "route": "Adaptive routing"}
CONDS = ["clean", "noise03", "drop30", "outage30", "drift"]
DISPLAY = ["Clean", "Noise", "Dropout", "Outage", "Drift"]
plt.rcParams.update({"font.size": 9, "svg.hashsalt": "micore-fuse-v6"})

def data(name):
    with (ROOT / "tables" / name).open(newline="") as f:
        return list(csv.DictReader(f))

def save(fig, name):
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / name, format="svg", metadata={"Date": None})
    plt.close(fig)

def main():
    (ROOT / "figures").mkdir(exist_ok=True)
    rows = {(int(r["budget"]), r["condition"], r["model"]): r
            for r in data("protected_summary.csv")}
    x = np.arange(5)
    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    for i, (m, label) in enumerate(LABELS.items()):
        y = [100 * float(rows[5, c, m]["final_accuracy"]) for c in CONDS]
        ax.bar(x + (i-1)*0.25, y, 0.25, label=label, edgecolor="black", linewidth=0.4)
    ax.set(xticks=x, xticklabels=DISPLAY, ylabel="Final accuracy (%)", ylim=(0, 100))
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False)
    ax.grid(axis="y", alpha=0.22)
    save(fig, "protected_robustness.svg")

    x = np.arange(3)
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    for i, budget in enumerate([0, 5]):
        y = [100 * float(rows[budget, "all", m]["final_accuracy"]) for m in LABELS]
        ax.bar(x + (i-0.5)*0.34, y, 0.34, label=f"Budget {budget}", edgecolor="black", linewidth=0.4)
    ax.set(xticks=x, xticklabels=list(LABELS.values()), ylabel="Equal-condition accuracy (%)", ylim=(0,100))
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False)
    ax.grid(axis="y", alpha=0.22)
    save(fig, "acquisition_budget.svg")

    contrasts = {(int(r["budget"]), r["condition"], r["lhs"], r["rhs"], r["metric"]): r
                 for r in data("protected_contrasts.csv")}
    fig, ax = plt.subplots(figsize=(6.0, 3.7))
    cc = CONDS + ["all"]
    rr = [contrasts[5,c,"route","drift","final"] for c in cc]
    y = np.arange(len(rr))
    delta = np.array([float(r["delta_pp"]) for r in rr])
    lo = np.array([float(r["descriptive_lo_pp"]) for r in rr])
    hi = np.array([float(r["descriptive_hi_pp"]) for r in rr])
    ax.errorbar(delta, y, xerr=[delta-lo, hi-delta], fmt="o", capsize=3)
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set(yticks=y, yticklabels=DISPLAY+["Equal-weight overall"], xlabel="Route minus drift-trained (percentage points)")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.22)
    save(fig, "routing_contrasts.svg")
    print("Wrote 3 vector figures from verified result tables.")

if __name__ == "__main__":
    main()
