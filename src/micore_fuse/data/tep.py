"""Tennessee Eastman runs (Rieth et al. 2017) as causal window features (docs/protocol.md Amendment 10, D-043)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from micore_fuse.data.liuice import STATS, feature_names

DERIVED = Path(__file__).resolve().parents[3] / "data" / "derived" / "tep_rieth2017"
S = [f"xmeas_{k}" for k in range(1, 23)] + [f"xmv_{k}" for k in range(1, 12)]
G = [f"xmeas_{k}" for k in range(23, 42)]  # composition analysers
TEP_INPUTS = frozenset(S + G)  # faultNumber, simulationRun and sample are never inputs
CLASSES = [0, 1, 2, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20]  # faults 3, 9, 15 excluded
WIN, STRIDE = 20, 5  # 1 h windows every 15 min at 3 min sampling
ONSET = {"training": 20, "testing": 160}  # last fault-free sample
FILES = {"training": ("TEP_FaultFree_Training", "TEP_Faulty_Training"),
         "testing": ("TEP_FaultFree_Testing", "TEP_Faulty_Testing")}
assert not set(STATS) - {"mean", "std", "slope", "last"}


def _open(name, root=DERIVED):
    """Memory-mapped (nrow, ncol) float32 view of one converted file, plus its column names."""
    meta = json.loads((Path(root) / f"{name}.json").read_text())
    X = np.memmap(Path(root) / f"{name}.f32", np.float32, "r", shape=(len(meta["columns"]), meta["nrow"]))
    return X, meta["columns"]


def window_features(x):
    """x: (T, d) one run. Causal windows of WIN samples ending every STRIDE samples; (n, 4d) features and 1-based end sample."""
    W = sliding_window_view(x, WIN, axis=0)[::STRIDE]
    t = np.arange(WIN) - (WIN - 1) / 2
    F = np.concatenate([W.mean(2), W.std(2), (W * t).sum(2) / (t**2).sum(), W[:, :, -1]], axis=1)
    return F, np.arange(len(W)) * STRIDE + WIN


def label(end, onset):
    """'pre' if the window ends at or before onset, 'fault' if it starts at or after onset, else None (dropped)."""
    start = end - WIN + 1
    return np.where(end <= onset, "pre", np.where(start >= onset, "fault", None))


def load(split, runs, classes=CLASSES, root=DERIVED):
    """Window features of simulationRun `runs` for every class in `classes`, from the training or testing files.
    Columns: run ('<fault>:<simulationRun>'), class, label, end, then feature_names(S + G)."""
    out = []
    for fname in FILES[split]:
        X, cols = _open(fname, root)
        fault, run = np.asarray(X[cols.index("faultNumber")]), np.asarray(X[cols.index("simulationRun")])
        sig = [cols.index(c) for c in S + G]
        for f in sorted(set(np.unique(fault).astype(int)) & set(classes)):
            for r in runs:
                rows = np.flatnonzero((fault == f) & (run == r))
                assert len(rows) and np.all(np.diff(X[cols.index("sample"), rows]) == 1)
                F, end = window_features(np.asarray(X[np.ix_(sig, rows)].T, dtype=np.float64))
                lab = np.full(len(end), "nominal", object) if f == 0 else label(end, ONSET[split])
                d = pd.DataFrame(F, columns=feature_names(S + G))
                d.insert(0, "end", end)
                d.insert(0, "label", lab)
                d.insert(0, "class", np.where(lab == "fault", f, 0))
                d.insert(0, "run", f"{f}:{r}")
                out.append(d[d["label"].notna()])
    return pd.concat(out, ignore_index=True)
