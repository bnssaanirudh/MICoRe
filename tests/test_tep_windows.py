import numpy as np

from micore_fuse.data.tep import CLASSES, G, S, STRIDE, WIN, label, window_features


def test_sets_classes_and_windows():
    assert len(S) == 33 and len(G) == 19 and not set(S) & set(G)
    assert len(CLASSES) == 18 and not {3, 9, 15} & set(CLASSES)
    x = np.arange(100, dtype=float)[:, None] * 3.0
    F, end = window_features(x)
    assert end[0] == WIN and np.all(np.diff(end) == STRIDE)
    assert np.isclose(F[0, 0], x[:WIN].mean()) and np.isclose(F[0, 2], 3.0) and F[0, 3] == x[WIN - 1, 0]


def test_window_is_causal():
    x = np.zeros((200, 1))
    base, end = window_features(x)
    x[150:] = 1e6
    changed, _ = window_features(x)
    keep = end < 151
    assert np.array_equal(base[keep], changed[keep])


def test_onset_labels():
    end = np.array([20, 25, 35, 40, 45])  # windows cover end-19 .. end
    assert list(label(end, 20)) == ["pre", None, None, "fault", "fault"]
