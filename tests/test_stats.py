import numpy as np

from micore_fuse.stats import cluster_boot, holm, two_sided_p


def test_single_recording_classes_still_resample():
    d = np.arange(20.0)
    dist = cluster_boot(d, np.arange(20), np.random.default_rng(0), n=500)  # every class has one recording
    assert dist.std() > 0.5


def test_multi_recording_classes_keep_their_share():
    d = np.r_[np.zeros(10), np.ones(10)]
    dist = cluster_boot(d, np.r_[np.zeros(10), np.ones(10)], np.random.default_rng(0), n=200)
    assert np.allclose(dist, 0.5)  # each class resampled inside itself: its mean never changes


def test_holm_and_p():
    assert holm([0.01, 0.04]) == [0.02, 0.04]
    assert holm([0.04, 0.01]) == [0.04, 0.02]
    assert two_sided_p(np.array([1.0, 2.0])) == 0.0
