"""Matched incumbent/fused classifier families with blocked cross-fitting (docs/protocol.md section 2)."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from micore_fuse.leakage import check_inputs

FAMILIES = {
    "logreg": [(f"C={c}", lambda c=c: LogisticRegression(C=c, max_iter=2000)) for c in (0.01, 0.1, 1, 10)],
    # protocol section 2 fixes 200 iterations; sklearn would otherwise early-stop on a random 10% split above 10,000 rows
    "hgb": [(f"depth={d}", lambda d=d: HistGradientBoostingClassifier(max_depth=d, learning_rate=0.1, max_iter=200,
                                                                       early_stopping=False, random_state=0)) for d in (3, 5)],
}


def crossfit(make, X, y, blocks, w=None):
    """Out-of-fold predicted probabilities: block b is predicted by a model fitted on every other block.
    Optional sample weights w are used for fitting only."""
    classes = np.unique(y)
    P = np.zeros((len(y), len(classes)))
    for b in np.unique(blocks):
        te = blocks == b
        m = make().fit(X[~te], y[~te]) if w is None else make().fit(X[~te], y[~te], sample_weight=w[~te])
        P[np.ix_(te, np.searchsorted(classes, m.classes_))] = m.predict_proba(X[te])
    return classes, P


def block_f1(y, pred, blocks):
    """Mean over blocks of macro-F1."""
    return float(np.mean([f1_score(y[blocks == b], pred[blocks == b], average="macro") for b in np.unique(blocks)]))


class ScaledLogReg:
    """Logistic regression with a scaler fitted on the training fold only (used where features are not pre-standardised)."""

    def __init__(self, C):
        self.C = C

    def fit(self, X, y, sample_weight=None):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-12
        self.m = LogisticRegression(C=self.C, max_iter=2000).fit((X - self.mu) / self.sd, y, sample_weight=sample_weight)
        self.classes_ = self.m.classes_
        return self

    def predict_proba(self, X):
        return self.m.predict_proba((X - self.mu) / self.sd)


FAMILIES_SCALED = {"logreg": [(f"C={c}", lambda c=c: ScaledLogReg(c)) for c in (0.01, 0.1, 1, 10)], "hgb": FAMILIES["hgb"]}


def select(family, X, y, blocks, w=None, families=FAMILIES):
    """Best hyperparameters of a family by blocked-CV macro-F1; returns (label, classes, probabilities, score)."""
    best = None
    for label, make in families[family]:
        classes, P = crossfit(make, X, y, blocks, w)
        score = block_f1(y, classes[P.argmax(1)], blocks)
        if best is None or score > best[3]:
            best = (label, classes, P, score)
    return best
