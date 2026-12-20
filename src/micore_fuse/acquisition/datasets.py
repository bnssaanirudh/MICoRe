"""Development-only adapters; new research splits must be frozen separately."""
import json
from pathlib import Path

import pandas as pd

from micore_fuse.data.chambers import S, G
from .replay import Episode

ROOT = Path(__file__).resolve().parents[3]


def chambers_development(recording, root=ROOT, limit=64):
    """Reject non-development IDs before opening any signals; omit labels/IDs."""
    root = Path(root)
    dev = json.loads((root / "results/protocol/splits.json").read_text())["chambers"]["development"]
    if recording not in dev:
        raise ValueError("only locked development recordings are allowed")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError("limit must be a positive integer")
    path = root / "data/raw/chambers_lt_interventions_standard_v1/lt_interventions_standard_v1" / f"uniform_{recording}.csv"
    df = pd.read_csv(path, usecols=["timestamp"] + S + G, nrows=limit).sort_values("timestamp")
    rows = tuple(tuple(None if pd.isna(v) else float(v) for v in row) for row in df[S + G].itertuples(index=False, name=None))
    return Episode(tuple(df["timestamp"]), tuple(S + G), rows)
