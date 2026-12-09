import numpy as np
import pytest

from micore_fuse import gates as g
from micore_fuse.descriptors import kl_tables, standardise_table, structural_table_liuice
from micore_fuse.synthetic import make_world, pair_table, sample


def test_kl_tables_recover_the_analytic_incremental_kl():
    w = make_world(np.random.default_rng(1), 6, d_s=1.0, d_g=1.0)
    y = np.repeat(np.arange(6), 20_000)
    xs, xg = sample(w, y, np.random.default_rng(2))
    T = kl_tables(xs, np.hstack([xs, xg]), y, 6, np.ones(len(y), bool))
    t = pair_table(w)
    np.testing.assert_allclose(T[t["i"], t["j"], 0], t["dD"], rtol=0.03, atol=0.03)  # Ledoit-Wolf shrinkage biases slightly
    np.testing.assert_allclose(T[t["i"], t["j"], 1], t["D_S"], rtol=0.03, atol=0.03)
    assert (T[..., 0] >= 0).all() and np.allclose(T, T.transpose(1, 0, 2))


def test_standardised_tables():
    T = standardise_table(structural_table_liuice(["nominal", "f_a", "f_b"]))
    off = ~np.eye(3, dtype=bool)
    assert abs(T[off].mean()) < 1e-9 and (T[~off] == 0).all()
    assert (structural_table_liuice(["nominal", "f_a"]) == 0).all()  # both channels constant with two classes


def toy_events():
    P0 = np.array([[.8, .1, .1], [.1, .8, .1], [.1, .1, .8], [.8, .1, .1]])
    P1 = np.array([[.1, .8, .1], [.8, .1, .1], [.1, .8, .1], [.8, .1, .1]])
    y = np.array([1, 1, 0, 0])
    return g.make_events(P0, P1, y, np.array([0, 0, 1, 1]), np.zeros(4, int), np.ones(4), np.ones(4))


def test_events_outcomes_and_features():
    ev = toy_events()
    assert ev["row"].tolist() == [0, 1, 2]  # row 3 agrees
    assert ev["o"].tolist() == [1, 2, 0]  # correction, flip, neutral
    assert ev["phi"].shape == (3, 8) and ev["phi"][0, 6] > 0  # evidence gain favours j for the correction
    assert ev["key"][0] == ev["key"][1]  # 0->1 and 1->0 are the same unordered pair


def planted(rng, K=8, per=40, gamma=1.5):
    """Events whose correction logit follows a pair descriptor that class effects cannot represent."""
    d = rng.standard_normal((K, K))
    d = (d + d.T) / 2
    dI = np.stack([d, np.zeros((K, K))], -1)
    i, j = np.array([(a, b) for a in range(K) for b in range(K) if a != b]).T
    i, j = np.repeat(i, per), np.repeat(j, per)
    logit = np.stack([np.zeros(len(i)), -0.5 + gamma * d[i, j], np.full(len(i), -1.0)], 1)
    p = np.exp(logit) / np.exp(logit).sum(1, keepdims=True)
    o = (rng.random(len(i))[:, None] > p.cumsum(1)).sum(1)
    n = len(i)
    ev = {"K": K, "row": np.arange(n), "i": i, "j": j, "y": j, "o": o, "rec": rng.integers(0, 6, n), "split": np.zeros(n, int),
          "w": np.ones(n), "phi": rng.standard_normal((n, 8)), "key": np.minimum(i, j) * K + np.maximum(i, j)}
    return ev, dI, np.zeros((1, K, K, 2))


def test_held_out_pair_has_no_pair_effect_and_no_support():
    ev, dI, dD = planted(np.random.default_rng(0), per=5)
    held = (ev["key"] == 0 * 8 + 1)
    fb = g.fold_blocks(ev, np.flatnonzero(~held), np.flatnonzero(held), dI, dD)
    assert (fb["test"]["pair"] == 0).all() and fb["train"]["pair"].any(1).all()  # every training event has its pair column
    assert (fb["test"]["phi"][:, 8:] < fb["train"]["phi"][:, 8:].min(0) + 1e-9).all()  # zero support is the minimum
    assert fb["test"]["cls"].sum(1).tolist() == [2.0] * held.sum()  # class effects stay available


def test_descriptors_help_held_out_pairs_when_planted_and_not_when_shuffled():
    rng = np.random.default_rng(3)
    ev, dI, dD = planted(rng)
    pair_ids = sorted(set(ev["key"]))
    folds = [pair_ids[k::4] for k in range(4)]  # pair folds
    lam = (1.0, 1.0, 10.0)
    def score(spec, donor=None):
        Ps, os = [], []
        for f in folds:
            t = np.flatnonzero(np.isin(ev["key"], f))
            fb = g.fold_blocks(ev, np.flatnonzero(~np.isin(ev["key"], f)), t, dI, dD, donor_I=donor)
            Ps.append(g.fit_predict(fb, spec, lam)); os.append(ev["o"][t])
        return g.logloss(np.vstack(Ps), np.concatenate(os), np.ones(sum(map(len, os))))
    base, phys = score(g.SPEC["G1+"]), score(g.SPEC["G2"])
    K = ev["K"]
    donor = g.permute_within(np.zeros(K * K, int), np.random.default_rng(4))  # placebo: shuffle the block across pairs
    placebo = score(g.SPEC["G2"], donor)
    assert phys < base - 0.01 and placebo > phys + 0.01


def test_threshold_utility_and_strata():
    ev = toy_events()
    u = g.utility(ev, 2.0)
    assert u.tolist() == [1, -2, 0]
    s = np.array([0.9, 0.8, 0.1])
    assert g.best_rate(s, u) == 1 / 3  # accept only the top event; accepting the flip lowers the total
    assert g.accept_top(s, 2 / 3).tolist() == [True, True, False]
    r = g.run_utility(ev, np.arange(3), np.array([True, True, True]), 2.0, {0: 100, 1: 100})
    np.testing.assert_allclose(r, [-0.01, 0.0])
    st = g.strata(np.arange(100), np.tile([0, 1], 50))
    donor = g.permute_within(st, np.random.default_rng(0))
    assert (st[donor] == st).all() and sorted(donor) == list(range(100))


def test_scalar_threshold_does_not_split_tied_scores():
    scores = np.array([0.9, 0.9, 0.1])
    # The first correction cannot be accepted without the flip at the same score.
    assert g.best_rate(scores, np.array([1.0, -2.0, 0.0])) == 0.0
    assert g.fit_threshold(scores, 0.0) is None
    assert not g.apply_threshold(scores, None).any()
    assert g.apply_threshold(scores, g.fit_threshold(scores, 2 / 3)).tolist() == [True, True, False]
    assert not g.apply_threshold(scores, g.fit_threshold(scores, 1 / 3)).any()
    # Other recordings use this score cutoff even when their override rate changes.
    assert g.apply_threshold(np.array([0.99, 0.85, 0.7]), g.fit_threshold(scores, 2 / 3)).tolist() == [True, False, False]


def test_placebo_keeps_directions_together_and_uses_only_observed_pairs():
    K = 5
    i, j = np.array([(0, 1), (0, 2), (0, 3), (1, 0), (2, 0), (3, 0), (1, 2)]).T
    ev = {"K": K, "i": i, "j": j, "key": np.minimum(i, j) * K + np.maximum(i, j),
          "phi": np.column_stack([np.zeros((len(i), 7)), [1, 1, 1, 0, 0, 0, 0]])}
    donor = g.placebo_donors(ev, np.random.default_rng(0)).reshape(K, K)
    observed = {(0, 1), (0, 2), (0, 3)}
    assert {(donor[a, b] // K, donor[a, b] % K) for a, b in observed} == observed
    assert any(donor[a, b] != a * K + b for a, b in observed)
    for a, b in observed:
        x, y = divmod(donor[a, b], K)
        assert donor[b, a] == y * K + x
    assert donor[1, 2] == 1 * K + 2  # different support/reliability stratum
    assert donor[2, 1] == 2 * K + 1
    assert donor[0, 4] == 4  # unobserved
    np.testing.assert_array_equal(np.diag(donor), np.arange(K) * (K + 1))


def test_fold_blocks_rejects_opposite_directions_of_the_same_pair():
    ev = toy_events()
    dI = np.zeros((3, 3, 2))
    dD = dI[None, ...]
    with pytest.raises(ValueError, match="held-out disagreement pairs"):
        g.fold_blocks(ev, np.array([0, 2]), np.array([1]), dI, dD)
