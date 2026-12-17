"""Figure for the seed-level TEP risk certificate (D-051), drawn only from results/tep/seed_ltt.json.

Calibration mean seed harm along the nested threshold grid (G2; G1+ is identical), the alpha targets, and the realised
test harm with its 95% seed-bootstrap interval at each certified threshold.
Output: research/amd_2026_12/submission/cep/tep_seed_certificate.pdf
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
R = json.loads((ROOT / "results/tep/seed_ltt.json").read_text())["gates"]["G2"]
OUT = ROOT / "research/amd_2026_12/submission/cep/tep_seed_certificate.pdf"

share = [100 * s for s in R["thresholds_share_accepted"]]
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.plot(share, [100 * v for v in R["calibration_mean_seed_harm"]], "o-", color="0.35", ms=3,
        label="Calibration mean (100 seeds)")
for alpha, colour in ((0.10, "tab:blue"), (0.05, "tab:orange"), (0.02, "tab:green")):
    r = R[f"alpha={alpha:g}"]
    ax.axhline(100 * alpha, color=colour, lw=0.8, ls="--")
    if r["certified"]:
        x, m, (lo, hi) = 100 * r["share_accepted"], 100 * r["test_mean_seed_harm"], r["test_seed_ci95"]
        ax.errorbar(x, m, yerr=[[m - 100 * lo], [100 * hi - m]], fmt="s", color=colour, capsize=3,
                    label=f"Test at certified threshold, α = {alpha:g}")
    else:
        ax.text(101, 100 * alpha, f"α = {alpha:g}: not certified", color=colour, va="bottom", ha="right", fontsize=8)
ax.set_xlabel("Share of disagreements eligible to fuse (%)")
ax.set_ylabel("Mean run harm per seed (%)")
ax.set_xlim(0, 102)
ax.set_ylim(0, 25)
ax.legend(fontsize=8, frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(OUT)
print(OUT.relative_to(ROOT))
