import numpy as np
import pandas as pd

from micore_fuse.baselines import block_f1, crossfit
from micore_fuse.data.chambers import time_blocks


def test_time_blocks_are_contiguous_and_balanced_per_recording():
    df = pd.DataFrame({"recording": ["a"] * 10 + ["b"] * 5, "timestamp": list(range(10)) + list(range(5))})
    b = time_blocks(df, 5)
    assert b[:10].tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4] and b[10:].tolist() == [0, 1, 2, 3, 4]


def test_crossfit_never_trains_on_the_block_it_predicts():
    seen = []

    class Spy:
        def fit(self, X, y):
            seen.append(set(X[:, 0].astype(int)))
            self.classes_ = np.unique(y)
            return self

        def predict_proba(self, X):
            return np.full((len(X), len(self.classes_)), 1 / len(self.classes_))

    X = np.arange(20, dtype=float).reshape(-1, 1)
    blocks = np.repeat(np.arange(4), 5)
    y = np.tile([0, 1], 10)
    crossfit(Spy, X, y, blocks)
    for b, train in zip(range(4), seen):
        assert train == set(range(20)) - set(range(5 * b, 5 * b + 5))


def test_crossfit_keeps_probability_rows_when_a_class_is_missing_from_training():
    from sklearn.linear_model import LogisticRegression

    X = np.arange(12, dtype=float).reshape(-1, 1)
    y = np.array([0, 0, 1, 1, 0, 1, 1, 2, 2, 2, 2, 0])
    blocks = np.repeat([0, 1, 2], 4)  # block 2 holds all but one of class 2, so its training fold nearly lacks it
    classes, P = crossfit(lambda: LogisticRegression(), X, y, blocks)
    assert classes.tolist() == [0, 1, 2] and np.allclose(P.sum(1), 1) and P.shape == (12, 3)


def test_scaled_logreg_scales_on_training_fold_only():
    from micore_fuse.baselines import ScaledLogReg

    X = np.r_[np.random.default_rng(0).normal(0, 1, (30, 2)), np.random.default_rng(1).normal(3, 1, (30, 2))]
    y = np.r_[np.zeros(30), np.ones(30)].astype(int)
    m = ScaledLogReg(1.0).fit(X, y)
    assert np.allclose(m.mu, X.mean(0))
    before = m.predict_proba(X[:5])
    m.predict_proba(X + 100)  # predicting must not refit the scaler
    assert np.allclose(m.mu, X.mean(0)) and np.allclose(before, m.predict_proba(X[:5]))


def test_hgb_runs_the_protocol_iterations_on_large_data():
    import numpy as np
    from micore_fuse.baselines import FAMILIES
    rng = np.random.default_rng(0)
    X, y = rng.standard_normal((12_000, 2)), rng.integers(0, 2, 12_000)  # above sklearn's 10,000-row early-stopping switch
    for _, make in FAMILIES["hgb"]:
        assert make().fit(X, y).n_iter_ == 200
