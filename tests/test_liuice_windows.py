import numpy as np

from micore_fuse.data.liuice import STRIDE, WIN, feature_names, window_features


def test_windows_are_causal_and_use_the_stated_statistics():
    x = np.arange(300, dtype=float).reshape(-1, 1) * np.array([[2.0]])
    F, end = window_features(x)
    assert end[0] == (WIN - 1) / 20 and np.allclose(np.diff(end), STRIDE / 20)
    mean, std, slope, last = F[0]
    assert np.isclose(mean, x[:WIN].mean()) and np.isclose(last, x[WIN - 1, 0]) and np.isclose(slope, 2.0)
    assert np.isclose(std, x[:WIN].std())


def test_window_never_sees_samples_after_its_end():
    x = np.zeros((300, 1))
    base, _ = window_features(x)
    x[250:] = 1e6  # change the future of the first windows
    changed, _ = window_features(x)
    n_unchanged = (250 - WIN) // STRIDE + 1  # windows ending before sample 250
    assert np.array_equal(base[:n_unchanged], changed[:n_unchanged])


def test_feature_names_match_layout():
    assert feature_names(["a", "b"]) == ["a:mean", "b:mean", "a:std", "b:std", "a:slope", "b:slope", "a:last", "b:last"]
