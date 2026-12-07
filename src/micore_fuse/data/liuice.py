"""LiU-ICE recordings, labels and causal window features (docs/protocol.md section 3)."""
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from micore_fuse.leakage import LIUICE_INPUTS, check_inputs, label_window
from micore_fuse.splits import liuice_class

RAW = Path(__file__).resolve().parents[3] / "data" / "raw" / "liuice_trainingdata_2027"
S0 = ["Intercooler_pressure", "intake_manifold_pressure", "air_mass_flow", "engine_speed", "throttle_position",
      "wastegate_position", "injected_fuel_mass"]  # D-022: faulted sensors plus signals every controller has
G = ["intercooler_temperature"]
FS, WIN, STRIDE, WLTP_ONSET = 20, 100, 20, 120.0  # 20 Hz, 5 s windows, 1 s stride
STATS = ("mean", "std", "slope", "last")


def onsets(raw=RAW):
    """Fault onset per FTP-75 recording from the organisers' file."""
    f = next(Path(raw).rglob("ftp75city2_fault_time.txt"))
    return {n: float(v) for n, v in (l.split() for l in f.read_text().splitlines()[1:] if l.strip())}


def window_features(x):
    """x: (T, d) signals. Causal windows of WIN samples ending every STRIDE samples; returns (n, 4d) and end times."""
    W = sliding_window_view(x, WIN, axis=0)[::STRIDE]  # (n, d, WIN); the first window ends at sample WIN-1
    t = np.arange(WIN) - (WIN - 1) / 2
    feats = [W.mean(2), W.std(2), (W * t).sum(2) / (t**2).sum(), W[:, :, -1]]
    return np.concatenate(feats, axis=1), (np.arange(len(W)) * STRIDE + WIN - 1) / FS


def feature_names(signals):
    return [f"{s}:{st}" for st in STATS for s in signals]


def recording_windows(name, raw=RAW, ons=None):
    """DataFrame of window features with columns recording, class, label ('pre'|'fault'|'nominal'), end, plus features.
    Windows between pre-onset and fault, and all windows of a fault recording that straddle onset, are dropped."""
    path = next(Path(raw).rglob(f"{name}.csv"))
    d = pd.read_csv(path)
    X, end = window_features(d[check_inputs(S0 + G, LIUICE_INPUTS)].to_numpy())
    cls = liuice_class(name)
    if cls == "nominal":
        lab = np.array(["nominal"] * len(end), dtype=object)
    else:
        onset = WLTP_ONSET if name.startswith("wltp") else (ons or onsets(raw))[name]
        lab = np.array([label_window(e - (WIN - 1) / FS, e, onset) for e in end], dtype=object)
    out = pd.DataFrame(X, columns=feature_names(S0 + G))
    out.insert(0, "end", end)
    out.insert(0, "label", lab)
    out.insert(0, "class", np.where(lab == "fault", cls, "nominal"))
    out.insert(0, "recording", name)
    return out[out["label"].notna()].reset_index(drop=True)
