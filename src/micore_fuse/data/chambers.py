"""Causal Chambers rows for the study (docs/protocol.md section 2)."""
from pathlib import Path

import pandas as pd

from micore_fuse.leakage import G, S, check_inputs, standardiser, train_only

RAW = Path(__file__).resolve().parents[3] / "data" / "raw" / "chambers_lt_interventions_standard_v1" / "lt_interventions_standard_v1"


def load(experiments, raw=RAW):
    """Rows of the named experiments (e.g. 'red_mid') with columns recording, target, timestamp, S, G."""
    parts = []
    for name in experiments:
        d = pd.read_csv(Path(raw) / f"uniform_{name}.csv", usecols=["timestamp"] + S + G)
        d.insert(0, "recording", name)
        d.insert(1, "target", "reference" if name == "reference" else name.rsplit("_", 1)[0])
        parts.append(d.sort_values("timestamp"))
    return pd.concat(parts, ignore_index=True)


def time_blocks(df, k=5):
    """Block index 0..k-1: each recording's rows (in time order) cut into k contiguous blocks."""
    return df.groupby("recording").cumcount().to_numpy() * k // df.groupby("recording")["timestamp"].transform("size").to_numpy()


def standardise(df, scaler):
    mean, std = scaler
    out = df.copy()
    out[S + G] = (df[S + G].to_numpy() - mean) / std
    return out


def scaler_from_reference(test_recordings, raw=RAW):
    """Mean and std of S∪G from the reference recording only (protocol section 2)."""
    return standardiser(train_only(load(["reference"], raw), test_recordings), test_recordings)


__all__ = ["load", "time_blocks", "standardise", "scaler_from_reference", "check_inputs", "S", "G"]
