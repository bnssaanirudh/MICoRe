import math

import numpy as np
import pytest

from micore_fuse.synthetic import (bayes_error, descriptor, identity_check, make_world, pair_table,
                                   shrinkage_risk, simulate_shrinkage)


def within(a, mc, se):
    return abs(mc - a) <= 4 * se + 1e-9


def test_closed_forms():
    assert bayes_error(0) == 0.5
    assert bayes_error(2) == pytest.approx(0.158655, abs=1e-6)  # Phi(-1)
    assert shrinkage_risk(0, 1, 0.5) == 0.5  # R(0) = tau^2
    assert shrinkage_risk(1e6, 1, 0.5) == pytest.approx(1e-6, rel=1e-3)


def test_world_hits_targets_and_has_exact_null_pair():
    t = pair_table(make_world(np.random.default_rng(1), 12, d_s=2.0, d_g=1.5))
    assert t["D_S"].mean() == pytest.approx(2.0) and t["dD"].mean() == pytest.approx(1.5)
    assert t["dD"][(t["i"] == 0) & (t["j"] == 1)] == pytest.approx(0, abs=1e-12)  # null group
    assert np.sum(t["dD"] < 1e-12) == 1
    pos = t["dD"][t["dD"] > 1e-12]
    assert np.quantile(pos, 0.9) / np.quantile(pos, 0.1) > 5  # wide spread across pairs


def test_incremental_identity_exact_and_deterministic():
    w = make_world(np.random.default_rng(2), 8, 1.0, 1.0)
    t = pair_table(w)
    np.testing.assert_allclose(t["D_full"] - t["D_S"], t["dD"], atol=1e-10)  # KL chain rule
    t2 = pair_table(make_world(np.random.default_rng(2), 8, 1.0, 1.0))
    np.testing.assert_array_equal(t["dD"], t2["dD"])


@pytest.mark.parametrize("pair", [(0, 1), (2, 5), (3, 7)])  # (0, 1) is the null pair
def test_monte_carlo_matches_closed_forms(pair):
    w = make_world(np.random.default_rng(3), 8, d_s=1.0, d_g=2.0)
    for name, (a, mc, se) in identity_check(w, *pair, 200_000, np.random.default_rng(4)).items():
        assert within(a, mc, se), (name, a, mc, se)


@pytest.mark.parametrize("n,r2", [(0, 0.5), (5, 0.5), (50, 0.75), (10, 0.0)])
def test_shrinkage_simulation_matches_formula(n, r2):
    a, b = simulate_shrinkage(np.random.default_rng(5), n, 1.0, 0.8, r2, reps=200)
    for sim, exact in ((a, shrinkage_risk(n, 1.0, 0.8 * (1 - r2))), (b, shrinkage_risk(n, 1.0, 0.8))):
        assert within(exact, sim.mean(), sim.std() / math.sqrt(len(sim)))
    if r2 == 0:  # no explained variance: the two estimators are identical
        np.testing.assert_array_equal(a, b)


def test_descriptor_noise():
    dD = pair_table(make_world(np.random.default_rng(6), 12, 1.0, 1.0))["dD"]
    rng = np.random.default_rng(7)
    np.testing.assert_array_equal(descriptor(dD, 0, rng), dD)
    noisy = descriptor(dD, 1.0, rng)
    assert (noisy >= 0).all() and 0 < np.corrcoef(noisy, dD)[0, 1] < 0.99
