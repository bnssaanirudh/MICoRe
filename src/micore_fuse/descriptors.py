"""Pair descriptors (proposal section 6.3): structural isolability and statistical distinguishability."""
import json
from pathlib import Path

import numpy as np
from sklearn.covariance import LedoitWolf

ROOT = Path(__file__).resolve().parents[2]


def kl_tables(X_S, X_SG, y, K, train):
    """Raw (K, K, 2) table of [Delta D, D(S)] from class Gaussians with one shared Ledoit-Wolf covariance, rows `train` only.

    D(S∪G) = ½ δ'Σ⁻¹δ on the joint, D(S) the same on the S block of that one fitted Σ (consistent marginalisation); Delta D is
    their difference and is >= 0 by the KL chain rule. X_S must be the first columns of X_SG.
    """
    X, yy = X_SG[train], y[train]
    mu = np.stack([X[yy == k].mean(0) for k in range(K)])
    Sig = LedoitWolf().fit(X - mu[yy]).covariance_
    d = mu[:, None, :] - mu[None, :, :]  # (K, K, dim)
    s = X_S.shape[1]
    quad = lambda M, v: 0.5 * np.einsum("abi,ij,abj->ab", v, np.linalg.inv(M), v)
    D_full, D_S = quad(Sig, d), quad(Sig[:s, :s], d[:, :, :s])
    return np.stack([np.maximum(D_full - D_S, 0.0), D_S], axis=-1)


def standardise_table(T):
    """Standardise each channel over the off-diagonal (ordered) pairs; constant channels become 0."""
    off = ~np.eye(len(T), dtype=bool)
    mu, sd = T[off].mean(0), T[off].std(0)
    return np.where(off[..., None], (T - mu) / np.where(sd > 0, sd, 1.0), 0.0)


def statistical_tables(X_S, X_SG, y, K, split):
    """(n_splits, K, K, 2) standardised [log(1+Delta D), log(1+D(S))]; table s is fitted on rows outside split s only."""
    out = []
    for s in np.unique(split):
        out.append(standardise_table(np.log1p(kl_tables(X_S, X_SG, y, K, split != s))))
    return np.stack(out)


def structural_table_chambers(classes, root=ROOT):
    """(K, K, 2) standardised [Delta I, I(S)] from the committed Chambers signatures (D-021)."""
    T = np.zeros((len(classes), len(classes), 2))
    idx = {c: n for n, c in enumerate(classes)}
    for r in json.loads((root / "results/structure/chambers_signatures.json").read_text())["pairs"]:
        a, b = (idx[c] for c in r["pair"])
        T[a, b] = T[b, a] = [int(r["I_SG"]) - int(r["I_S"]), int(r["I_S"])]
    return standardise_table(T)


def structural_table_liuice(classes):
    """(K, K, 2) standardised [Delta I, I(S0)] for LiU-ICE (D-022): the four faults are detectable on S0 (nominal vs fault: I = 1,
    Delta I = 0) and no fault pair is isolable on S0 but all six are once y_T_ic is added (I = 0, Delta I = 1)."""
    T = np.zeros((len(classes), len(classes), 2))
    for a, ca in enumerate(classes):
        for b, cb in enumerate(classes):
            if a != b:
                T[a, b] = [0, 1] if "nominal" in (ca, cb) else [1, 0]
    return standardise_table(T)
