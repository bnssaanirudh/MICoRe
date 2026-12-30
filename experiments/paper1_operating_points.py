"""D-081 descriptive archive report; never fit, retune, or export unit IDs.

Run as python -m experiments.paper1_operating_points --output OUTSIDE_REPO.
All coverage is actual accepted / evaluated windows unless explicitly labelled
as disagreement coverage. No new threshold selection or significance tests.
"""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd


METRICS = ["utility", "harm", "override_rate", "flip_rate", "correction_rate"]
COUNTS = ["c", "h", "a", "n"]


def read_csv(archive, name):
    with archive.open(name) as handle:
        return pd.read_csv(handle)


def units(frame, keys, kind):
    """TEP: average class runs per seed; physical: sum segments per recording."""
    if frame.empty or frame.duplicated(keys + ["seed", "fault"]).any():
        raise ValueError("empty or duplicate unit/fault rows")
    x = frame.copy()
    a = x[COUNTS].to_numpy(dtype=float)
    if not (np.isfinite(a).all() and (a == np.floor(a)).all() and
            (a >= 0).all() and (x.n > 0).all() and
            (x.c + x.h <= x.a).all() and (x.a <= x.n).all()):
        raise ValueError("invalid counts")
    group = keys + ["seed"]
    if kind == "recording":
        x = x.groupby(group, sort=True, as_index=False)[COUNTS].sum()
    elif kind == "seed":
        if not x.groupby(group).fault.nunique().eq(18).all():
            raise ValueError("incomplete TEP class group")
    else:
        raise ValueError(kind)
    x["utility"] = (x.c - x.beta * x.h) / x.n
    x["harm"] = (x.h > 0).astype(int)
    x["override_rate"] = x.a / x.n
    x["flip_rate"] = x.h / x.n
    x["correction_rate"] = x.c / x.n
    return x.groupby(group, sort=True, as_index=False)[METRICS].mean()


def summarize(frame, keys, kind, expected):
    u = units(frame, keys, kind)
    g = u.groupby(keys, sort=True)
    sizes = g.size()
    if not sizes.eq(expected).all():
        raise ValueError(f"expected {expected} units per configuration")
    out = g[METRICS].mean().join(sizes.rename("evaluation_units")).reset_index()
    out["statistical_unit"] = kind
    return out


def coverage(metrics, thresholds, keys):
    """Keep denominators visible; no comparison across different eligible sets."""
    a = metrics.groupby(keys, as_index=False)[["a", "n"]].sum()
    t = thresholds.copy()
    if t.duplicated(keys).any():
        raise ValueError("duplicate threshold row")
    joined = t.merge(a, on=keys, how="left", validate="one_to_one")
    if not ((joined.accepted == joined.a).all() and (joined.n > 0).all() and
            (joined.eligible <= joined.disagreements).all() and
            (joined.accepted <= joined.disagreements).all()):
        raise ValueError("threshold count mismatch")
    joined["actual_window_override"] = joined.accepted / joined.n
    joined["actual_disagreement_override"] = joined.accepted / joined.disagreements.replace(0, np.nan)
    return joined.drop(columns="a")


def calibration_pairs(frame):
    keys = ["shard", "head"]
    metrics = ["ece", "brier", "log_loss"]
    if frame.duplicated(keys + ["calibration"]).any():
        raise ValueError("duplicate calibration pair")
    raw = frame[frame.calibration == "raw"].set_index(keys)[metrics]
    temp = frame[frame.calibration == "temperature"].set_index(keys)[metrics]
    if raw.empty or set(raw.index) != set(temp.index) or len(frame) != len(raw) + len(temp):
        raise ValueError("missing calibration pair")
    if not np.isfinite(raw.to_numpy()).all() or not np.isfinite(temp.to_numpy()).all():
        raise ValueError("nonfinite calibration scores")
    out = raw.add_suffix("_raw").join(temp.add_suffix("_temperature"))
    for m in metrics:
        out[m + "_delta"] = out[m + "_temperature"] - out[m + "_raw"]
    return out.reset_index()


def report(root, output):
    if output.resolve().is_relative_to(root.resolve()):
        raise ValueError("output must be outside the repository")
    source = root / "results/paper1/full_evidence"
    manifest = json.loads((source / "manifest.json").read_text())
    output.mkdir(parents=True, exist_ok=False)
    receipt = {"scope": "retrospective archived aggregates only", "archives": {}}
    for letter in "ABCD":
        ref = manifest[letter]
        path = source / ref["archive"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != ref["sha256"]:
            raise ValueError(f"archive checksum mismatch: {letter}")
        with zipfile.ZipFile(path) as z:
            if letter == "A":
                x = read_csv(z, "all_run_metrics.csv")
                keys = ["family", "beta", "regime", "gate"]
                summary = summarize(x, keys, "seed", 50)
                t = read_csv(z, "all_thresholds.csv").rename(columns={"test_eligible": "eligible", "test_all_disagreements": "disagreements"})
                cov = coverage(x, t, ["fold"] + keys)
            elif letter == "B":
                cal = read_csv(z, "calibration_run_grid.csv").assign(beta=2)
                test = read_csv(z, "test_run_metrics.csv").assign(beta=2)
                for name, frame, keys in [("calibration", cal, ["gate", "grid_index", "beta"]),
                                          ("selected_test", test, ["gate", "alpha", "procedure", "beta"])]:
                    table = summarize(frame, keys, "seed", 100)
                    if len(table) != (80 if name == "calibration" else 24):
                        raise ValueError(f"unexpected B {name} grid size")
                    table.to_csv(output / f"B_{name}.csv", index=False)
                read_csv(z, "calibration_curve.csv").drop(columns="p_naive_run_binomial_INVALID").to_csv(output / "B_calibration_tests.csv", index=False)
                read_csv(z, "test_selected_summary.csv").to_csv(output / "B_selected_test_intervals.csv", index=False)
                receipt["archives"][letter] = {"sha256": digest, "rows": len(cal) + len(test), "calibration_points": 80, "selected_test_points": 24}
                if len(cal) + len(test) != ref["metric_records"]:
                    raise ValueError("B row count mismatch")
                continue
            else:
                x = read_csv(z, "all_run_metrics.csv")
                keys = ["family", "beta", "regime", "method"]
                # C deliberately keeps the two overlapping recording profiles separate.
                summary = summarize(x, (["split"] if letter == "C" else []) + keys,
                                    "recording", 20 if letter == "C" else 41)
                t = read_csv(z, "thresholds.csv").rename(columns={"test_eligible": "eligible", "test_disagreements": "disagreements", "test_accepted": "accepted"})
                cov = coverage(x, t, ["shard", "beta", "regime", "method"])
                calibration_pairs(read_csv(z, "classifier.csv")).to_csv(output / f"{letter}_calibration_pairs.csv", index=False)
            if len(x) != ref["metric_records"]:
                raise ValueError(f"row count mismatch: {letter}")
            summary.to_csv(output / f"{letter}_operating_points.csv", index=False)
            cov.to_csv(output / f"{letter}_coverage.csv", index=False)
            receipt["archives"][letter] = {"sha256": digest, "rows": len(x), "operating_points": len(summary), "coverage_rows": len(cov)}
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(report(Path(__file__).resolve().parents[1], args.output), indent=2))

