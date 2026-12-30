import numpy as np

from experiments.phase6_protocol_sensitivity import above_floor, dev_threshold


def test_floor_needs_events_and_recordings():
    key = np.r_[np.zeros(10), np.ones(10), np.full(9, 2)].astype(int)
    rec = np.r_[np.arange(10) % 2, np.zeros(10), np.arange(9) % 3].astype(int)
    assert above_floor(key, rec).tolist() == [True] * 10 + [False] * 19  # one recording only; nine events only


def test_dev_threshold_reproduces_the_rate():
    s = np.array([0.1, 0.9, 0.5, 0.7])
    assert dev_threshold(s, 0.5) == 0.7
    assert (s >= dev_threshold(s, 0.5)).sum() == 2
