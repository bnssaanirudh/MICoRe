"""Audit committed aggregate evidence only; no fitting, prediction, or raw data.

Run from repository root: python -m experiments.paper1_fasttrack_preflight
This is an integrity check of already released tables, not a new experiment.
Pairs are shard/head comparisons, not independent samples.
"""
import csv
import hashlib
import json
import math
from pathlib import Path

METRICS = ("ece", "brier", "log_loss")


def check_runs(rows):
    count = 0
    for i, row in enumerate(rows, 2):
        c, h, a, n, beta = (int(row[k]) for k in ("c", "h", "a", "n", "beta"))
        if not (beta == 2 and n > 0 and 0 <= c and 0 <= h and c + h <= a <= n):
            raise ValueError(f"row {i}: invalid beta or counts")
        if int(row["harm"]) != int(h > 0):
            raise ValueError(f"row {i}: inconsistent harm")
        for name, expected in (("utility", (c - beta*h)/n),
                               ("override_rate", a/n)):
            if not math.isclose(float(row[name]), expected, rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"row {i}: inconsistent {name}")
        count += 1
    if count == 0:
        raise ValueError("empty run metrics")
    return count


def check_calibration(rows):
    pairs = {}
    for row in rows:
        key = (row["shard"], row["head"])
        kind = row["calibration"]
        if kind not in ("raw", "temperature") or kind in pairs.setdefault(key, {}):
            raise ValueError(f"invalid or duplicate calibration: {key}, {kind}")
        values = {metric: float(row[metric]) for metric in METRICS}
        if (any(not math.isfinite(v) or v < 0 for v in values.values())
                or values["ece"] > 1):
            raise ValueError(f"invalid calibration metric: {key}")
        pairs[key][kind] = values
    if not pairs:
        raise ValueError("empty calibration metrics")
    improvements = dict.fromkeys(METRICS, 0)
    for key, pair in pairs.items():
        if set(pair) != {"raw", "temperature"}:
            raise ValueError(f"missing calibration pair: {key}")
        for metric in METRICS:
            improvements[metric] += int(pair["temperature"][metric] < pair["raw"][metric])
    return {"pairs": len(pairs), "strict_improvements": improvements}


def audit(root):
    receipt = {}
    for notebook, benchmark in (("c", "Chambers"), ("d", "LiU-ICE")):
        prefix = root / "results" / "paper1" / f"notebook_{notebook}"
        record = {}
        for name, check in (("run_metrics_beta2.csv", check_runs),
                            ("classifier.csv", check_calibration)):
            path = prefix / name
            with path.open(encoding="utf-8", newline="") as handle:
                result = check(csv.DictReader(handle))
            record[name] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                            "result": result}
        receipt[benchmark] = record
    return receipt


if __name__ == "__main__":
    print(json.dumps(audit(Path(__file__).resolve().parents[1]), indent=2, sort_keys=True))
