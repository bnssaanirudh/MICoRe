"""Render frozen published-data outputs; never fit models or read raw data."""
import csv
import hashlib
import json
import math
from pathlib import Path

SOURCES = {
    "primary": "results/phase6/test_chambers_heldout.json",
    "harm": "results/phase6/harm_chambers.json",
    "tep": "results/tep/seed_ltt.json",
    "learning": "results/phase6/learning_curve_chambers.json",
    "shift": "results/phase6/h5_liuice.json",
}


def _interval(bounds):
    low, high = bounds
    if not all(math.isfinite(v) for v in bounds) or low > high:
        raise ValueError("invalid confidence interval")
    return low, high


def _rate(k, n):
    if not isinstance(k, int) or not isinstance(n, int) or not 0 <= k <= n or n <= 0:
        raise ValueError("invalid counts or denominator")
    return k / n


def build_tables(sources):
    """Values and intervals retain their original units; no new inference."""
    for name, data in sources.items():
        if data["provenance"]["git_dirty"] is not False:
            raise ValueError(f"dirty or unknown source provenance: {name}")
    c = sources["primary"]["chambers_test_heldout"]
    primary = c["primary_endpoint"]["contrast"]
    if primary != f"G3-{c['comparator']}" or "held-out-pair" not in c["estimand"]:
        raise ValueError("expected frozen held-out-pair primary estimand")
    contrasts = []
    for name, row in c["contrasts_beta2"].items():
        low, high = _interval(row["ci95"])
        if not low <= row["mean"] <= high:
            raise ValueError("contrast mean outside saved interval")
        contrasts.append(dict(contrast=name, primary=name == primary, mean=row["mean"], ci_low=low,
                              ci_high=high, p_bootstrap=row["p_bootstrap_two_sided"],
                              p_holm=c["holm_adjusted_p"].get(name), source=SOURCES["primary"],
                              json_path=f"chambers_test_heldout.contrasts_beta2.{name}"))
    harm = []
    for name, row in sources["harm"]["harm"].items():
        low, high = _interval(row["share_ci95_clopper_pearson"])
        harm.append(dict(gate=name, any_flip_recordings=row["recordings_with_a_flip"],
                         recordings=row["recordings"],
                         any_flip_share=_rate(row["recordings_with_a_flip"], row["recordings"]),
                         ci_low=low, ci_high=high, mean_window_flip_rate=row["mean_flip_rate"],
                         source=SOURCES["harm"], json_path=f"harm.{name}"))
    tep = []
    t = sources["tep"]
    for name, gate in t["gates"].items():
        for key, row in gate.items():
            if not key.startswith("alpha="):
                continue
            alpha = float(key.split("=", 1)[1])
            certified = row["certified"]
            low, high = _interval(row["test_seed_ci95"]) if certified else (None, None)
            mean = row.get("test_mean_seed_harm") if certified else None
            if certified and not (0 <= low <= mean <= high <= 1):
                raise ValueError("invalid seed-level interval")
            if not certified and row["share_accepted"] != 0:
                raise ValueError("uncertified threshold must not be reported as eligible")
            tep.append(dict(gate=name, alpha=alpha, calibration_certified=certified,
                            development_quantile_position=row["share_accepted"],
                            calibration_seeds=t["calibration_seeds"], test_seeds=t["test_seeds"],
                            observed_mean_seed_harm=mean, ci_low=low, ci_high=high,
                            source=SOURCES["tep"], json_path=f"gates.{name}.{key}"))
    learning = []
    curve = sources["learning"]["learning_curve_chambers"]
    for level in ("0", "1", "2", "all"):
        for name in ("G3-G1+", "G3-G2S"):
            row = curve["levels"][level][name]
            low, high = _interval(row["ci95"])
            learning.append(dict(retained_related_pairs=level, contrast=name, mean=row["mean"],
                                 ci_low=low, ci_high=high, source=SOURCES["learning"],
                                 json_path=f"learning_curve_chambers.levels.{level}.{name}"))
    h2 = curve["H2"]
    low, high = _interval(h2["ci95"])
    h2_rows = [dict(contrast="(G3-G1+ at k=0) - (G3-G1+ at k=all)", mean=h2["mean"],
                    ci_low=low, ci_high=high, p_bootstrap=h2["p_bootstrap_two_sided"], supported=h2["supported"],
                    source=SOURCES["learning"], json_path="learning_curve_chambers.H2")]
    shift = []
    sd = sources["shift"]
    for name, row in sd["studies"].items():
        low, high = _interval(row["shifted_ci95"])
        shift.append(dict(study=name, recordings=len(row["test_recordings"]), comparator=sd["comparator"],
                          G3_utility=row["utility"]["G3"], comparator_utility=row["utility"][sd["comparator"]],
                          shifted_gap=row["shifted_G3_minus_C"], gap_ci_low=low, gap_ci_high=high,
                          in_distribution_gap=row["in_distribution_G3_minus_C"], delta_hat=row["delta_hat"],
                          tolerance=sd["delta"], gap_tolerance_pass=row["pass"], source=SOURCES["shift"],
                          json_path=f"studies.{name}"))
    return {"chambers_contrasts": contrasts, "chambers_harm": harm, "tep_seed_harm": tep,
            "chambers_learning": learning, "chambers_H2": h2_rows, "liuice_shift": shift}


def _figures(tables, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with plt.rc_context({"svg.hashsalt": "micore-paper-assets", "font.size": 10}):
        rows = tables["chambers_contrasts"]
        fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
        for i, r in enumerate(rows):
            ax.errorbar(r["mean"], i, xerr=[[r["mean"] - r["ci_low"]], [r["ci_high"] - r["mean"]]],
                        fmt="o", capsize=3, color="#116466" if r["primary"] else "#49566b")
        ax.set(yticks=range(len(rows)), yticklabels=[r["contrast"] for r in rows],
               xlabel="Run-averaged utility difference (beta = 2); saved 95% interval",
               title="Chambers: held-out disagreement pairs")
        ax.axvline(0, color="#888888", lw=1, ls="--")
        ax.invert_yaxis()
        fig.savefig(output / "chambers_contrasts.svg", metadata={"Date": None})
        plt.close(fig)
        # Show every gate separately; identical results must not be mistaken for independent replications.
        gates = list(dict.fromkeys(r["gate"] for r in tables["tep_seed_harm"]))
        fig, axes = plt.subplots(1, len(gates), figsize=(4.2 * len(gates), 4.4), squeeze=False, layout="constrained")
        for ax, gate in zip(axes[0], gates):
            rows = [r for r in tables["tep_seed_harm"] if r["gate"] == gate and r["calibration_certified"]]
            for i, r in enumerate(rows):
                y = 100 * r["observed_mean_seed_harm"]
                ax.errorbar(i, y, yerr=[[y - 100 * r["ci_low"]], [100 * r["ci_high"] - y]],
                            fmt="o", capsize=4, color="#116466")
                ax.plot(i, 100 * r["alpha"], "_", ms=19, color="#bb4930")
            ax.set(xticks=range(len(rows)), xticklabels=[f"{100*r['alpha']:g}%" for r in rows],
                   xlabel="Nominal calibration target", ylabel="Mean test seed harm (%)", title=f"TEP: {gate}")
            ax.set_ylim(bottom=0)
        fig.suptitle("Dots: observed harm with 95% intervals; red marks: nominal targets")
        fig.savefig(output / "tep_seed_harm.svg", metadata={"Date": None})
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(7, 4.6), layout="constrained")
        for name, color in (("G3-G1+", "#116466"), ("G3-G2S", "#bb4930")):
            rows = [r for r in tables["chambers_learning"] if r["contrast"] == name]
            mean = [r["mean"] for r in rows]
            ax.errorbar(range(len(rows)), mean,
                        yerr=[[r["mean"] - r["ci_low"] for r in rows], [r["ci_high"] - r["mean"] for r in rows]],
                        fmt="o-", capsize=3, label=name, color=color)
        ax.axhline(0, color="#888888", lw=1, ls="--")
        ax.set(xticks=range(4), xticklabels=["0", "1", "2", "all"],
               xlabel="Retained class-sharing development pairs per held-out pair",
               ylabel="Run-averaged utility difference (beta = 2)", title="Chambers learning curve; saved 95% intervals")
        ax.legend()
        fig.savefig(output / "chambers_learning.svg", metadata={"Date": None})
        plt.close(fig)
        rows = tables["liuice_shift"]
        fig, axes = plt.subplots(1, 2, figsize=(9, 4.5), layout="constrained")
        for offset, key, color in ((-0.17, "G3_utility", "#116466"), (0.17, "comparator_utility", "#49566b")):
            axes[0].bar([i + offset for i in range(len(rows))], [r[key] for r in rows], width=0.32,
                        label="G3" if key == "G3_utility" else rows[0]["comparator"], color=color)
        axes[0].set(xticks=range(len(rows)), xticklabels=[r["study"] for r in rows],
                    ylabel="Run-averaged utility (beta = 2)", title="Absolute utility under shift")
        axes[0].legend()
        for i, r in enumerate(rows):
            axes[1].errorbar(i, r["shifted_gap"], yerr=[[r["shifted_gap"] - r["gap_ci_low"]],
                                                     [r["gap_ci_high"] - r["shifted_gap"]]], fmt="o", capsize=4, color="#116466")
        axes[1].set(xticks=range(len(rows)), xticklabels=[r["study"] for r in rows],
                    ylabel="G3 minus comparator; saved 95% interval", title="Relative gap under shift")
        for ax in axes:
            ax.axhline(0, color="#888888", lw=1, ls="--")
        fig.suptitle("LiU-ICE exploratory shifts at the matched rate: a stable gap is not stable absolute performance")
        fig.savefig(output / "liuice_shift.svg", metadata={"Date": None})
        plt.close(fig)


def write_assets(root, output, figures=True):
    """Write deterministic assets plus hashes of the exact input bytes and generator code."""
    root, output = Path(root).resolve(), Path(output).resolve()
    protected = [root / "results", root / "data", root / "history", root / "src", root / "tests"]
    if output == root or any(output == p or p in output.parents for p in protected):
        raise ValueError("output must not overwrite evidence, code, or the repository root")
    raw = {name: (root / path).read_bytes() for name, path in SOURCES.items()}
    sources = {name: json.loads(data) for name, data in raw.items()}
    tables = build_tables(sources)
    output.mkdir(parents=True, exist_ok=True)
    lines = ["# Frozen-result paper tables", "", "Generated from results only. No models were refitted.", ""]
    for name, rows in tables.items():
        columns = list(rows[0])
        with (output / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        display = [c for c in columns if c not in ("source", "json_path")]
        fmt = lambda v: "NA" if v is None else f"{v:.6g}" if isinstance(v, float) else str(v)
        lines += [f"## {name}", "", "| " + " | ".join(display) + " |", "| " + " | ".join("---" for _ in display) + " |"]
        lines += ["| " + " | ".join(fmt(row[c]) for c in display) + " |" for row in rows]
        lines += ["", f"Source: {rows[0]['source']}; exact JSON paths are included in the CSV.", ""]
    lines += ["## Interpretation", "", "The primary contrast includes zero; it does not establish equivalence. Structural placebos are descriptive. Holm values are shown only for their saved families. Physical harm is empirical. TEP was added separately after the physical results; development quantile positions are not test acceptance rates. Amendment 11 treats 100 simulator seeds per split as independent units; 10% and 5% targets pass retrospectively under stated assumptions, 2% does not. The TEP G2 rows used an all-zero structural block, so they repeat G1+ and are not a descriptor test (D-080). The LiU-ICE shift rows rank the test batch at the development rate; with development-fixed thresholds both studies exceed the 0.02 tolerance (D-083). The old independent-run analysis is superseded. TEP's near-zero placebo p-value is excluded as a documented rounding artefact (D-044).", ""]
    (output / "tables.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    if figures:
        _figures(tables, output)
    digest = lambda b: hashlib.sha256(b).hexdigest()
    names = [f"{n}.csv" for n in tables] + ["tables.md"]
    if figures:
        names += ["chambers_contrasts.svg", "tep_seed_harm.svg", "chambers_learning.svg", "liuice_shift.svg"]
    manifest = {
        "inputs": {SOURCES[n]: {"sha256": digest(b), "experiment_provenance": sources[n]["provenance"]} for n, b in raw.items()},
        "generator": {"src/micore_fuse/reporting.py": digest(Path(__file__).read_bytes())},
        "outputs": {n: digest((output / n).read_bytes()) for n in names},
        "new_experiment": False,
    }
    (output / "sources.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return tables
