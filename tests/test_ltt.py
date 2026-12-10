import numpy as np

from micore_fuse.ltt import fixed_sequence, p_binomial, p_hoeffding


def test_fixed_sequence_stops_at_first_non_rejection():
    assert fixed_sequence([0.01, 0.02, 0.5, 0.01], 0.1) == 1  # the later 0.01 is never reached
    assert fixed_sequence([0.5, 0.01], 0.1) == -1  # no certificate: keep the incumbent
    assert fixed_sequence([], 0.1) == -1


def test_p_values():
    assert p_hoeffding(0.2, 300, 0.1) == 1.0
    assert np.isclose(p_hoeffding(0.0, 300, 0.1), np.exp(-6.0))
    assert p_binomial(0, 300, 0.02) < 0.01 < p_binomial(3, 300, 0.02)


def test_binomial_certificate_is_valid():
    # true harm rate equal to alpha: the certificate must be issued at most delta of the time
    rng, n, alpha, delta = np.random.default_rng(0), 300, 0.05, 0.1
    rejections = [p_binomial(rng.binomial(n, alpha), n, alpha) <= delta for _ in range(4000)]
    assert np.mean(rejections) <= delta + 0.015
