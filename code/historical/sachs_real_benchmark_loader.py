"""
Real Sachs benchmark integration scaffold for MICoRe-ARM.

Expected CaPS-format files:
    data_n11672.pkl
    DAG.npy

CaPS's public loader stores the Sachs conditions as a Python list of arrays,
then concatenates them and uses each list index as an environment identifier.

This script intentionally does not assume intervention target labels.
Provide an optional JSON mapping only when evaluating target recovery.
"""

from pathlib import Path
import argparse
import json
import pickle
import numpy as np
import pandas as pd


def load_caps_sachs(root: str, n: int = 11672, normalize: bool = True):
    root = Path(root)
    A = np.load(root / "DAG.npy")
    with open(root / f"data_n{n}.pkl", "rb") as f:
        conditions = pickle.load(f)

    arrays = [np.asarray(x, dtype=np.float32) for x in conditions]
    full = np.concatenate(arrays, axis=0)

    if normalize:
        mu = full.mean(axis=0)
        sd = full.std(axis=0) + 1e-8
        arrays = [(x - mu) / sd for x in arrays]

    X = np.concatenate(arrays, axis=0)
    env = np.concatenate([
        np.full(len(x), i, dtype=np.int64)
        for i, x in enumerate(arrays)
    ])

    return X, env, A, arrays


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--n", type=int, default=11672)
    p.add_argument("--target-map", default=None,
                   help="Optional JSON environment->target list for evaluation only.")
    args = p.parse_args()

    X, env, A, conditions = load_caps_sachs(args.root, args.n)
    print("Samples:", X.shape)
    print("Environments:", len(conditions))
    print("Graph shape:", A.shape)

    if args.target_map:
        target_map = json.loads(Path(args.target_map).read_text())
        print("Loaded evaluation target map for", len(target_map), "environments")

    pd.DataFrame({
        "environment": np.unique(env),
        "n_samples": [np.sum(env == u) for u in np.unique(env)]
    }).to_csv("sachs_environment_counts.csv", index=False)


if __name__ == "__main__":
    main()
