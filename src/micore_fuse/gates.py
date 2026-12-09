"""Gate family for selective diagnostic updates (docs/protocol.md sections 5-7; proposal section 6.4).

An event is a row or window where the incumbent f0 and the fused f1 disagree (i -> j). Outcome o: 0 neutral, 1 correction, 2 flip.
A gate is a multinomial logistic model of o with shared features and optional class, pair and descriptor effects; ridge penalties
on each effect group are Gaussian priors (columns are rescaled by 1/sqrt(penalty)). A held-out pair has no pair column, so its
pair effect is at the prior mean 0 while class and descriptor effects stay available.
"""
import warnings

import numpy as np
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

GRID = (0.01, 0.1, 1.0, 10.0, 100.0)
# gate -> (class effects, pair effects, structural block, statistical block)
SPEC = {"G0": (0, 0, 0, 0), "G1": (0, 1, 0, 0), "G1+": (1, 1, 0, 0), "G2": (1, 1, 1, 0), "G2S": (1, 1, 0, 1), "G3": (1, 1, 1, 1)}
EPS = 1e-3


def make_events(P0, P1, y, rec, split, w, rg):
    """Disagreement events from out-of-fold probabilities (n, K) and integer labels y, recordings rec, splits and weights w.
    rg is the per-row reliability flag of G (1 = inside the training range)."""
    n, K = P0.shape
    i, j = P0.argmax(1), P1.argmax(1)
    e = np.flatnonzero(i != j)
    i, j, r = i[e], j[e], np.arange(len(e))
    p = lambda P: np.clip(P[e], EPS, 1 - EPS)
    q0, q1 = p(P0), p(P1)
    margin = lambda P: np.sort(P[e], axis=1)[:, -1] - np.sort(P[e], axis=1)[:, -2]
    phi = np.column_stack([q0[r, i], q0[r, j], q1[r, i], q1[r, j], margin(P0), margin(P1),
                           np.log(q1[r, j] / q1[r, i]) - np.log(q0[r, j] / q0[r, i]), rg[e]])
    o = np.where((j == y[e]) & (i != y[e]), 1, np.where((i == y[e]) & (j != y[e]), 2, 0))
    return {"K": K, "row": e, "i": i, "j": j, "y": y[e], "o": o, "rec": rec[e], "split": split[e],
            "w": w[e], "phi": phi, "key": np.minimum(i, j) * K + np.maximum(i, j)}


def fold_blocks(ev, train, test, dI, dD, donor_I=None, donor_D=None):
    """Design blocks for fitting on events `train` and predicting `test`. Support (log events and recordings of the unordered
    pair among training events) is 0 for a pair absent from training. donor_* optionally permute a descriptor block across
    ordered pairs: pair p gets the descriptor of pair donor[p]."""
    K, key, R = ev["K"], ev["key"], ev["rec"].max() + 1
    if np.intersect1d(key[train], key[test]).size:
        raise ValueError("held-out disagreement pairs appear in gate training")
    cnt = np.bincount(key[train], minlength=K * K)
    nrec = np.bincount(np.unique(key[train].astype(np.int64) * R + ev["rec"][train]) // R, minlength=K * K)
    base = np.column_stack([ev["phi"], np.log1p(cnt[key]), nrec[key]])
    mu, sd = base[train].mean(0), base[train].std(0)
    base = (base - mu) / np.where(sd > 1e-8, sd, 1.0)  # constant columns (e.g. equal pair counts) stay 0, not huge
    pid = ev["i"] * K + ev["j"]
    lookup = lambda donor: pid if donor is None else donor[pid]
    desc = lambda tab, donor, s: (tab[lookup(donor) // K, lookup(donor) % K] if s is None
                                  else tab[s, lookup(donor) // K, lookup(donor) % K])
    I, D = desc(dI, donor_I, None), desc(dD, donor_D, ev["split"])
    cls = np.hstack([np.eye(K)[ev["i"]], np.eye(K)[ev["j"]]])
    cols = np.unique(pid[train])
    pair = (pid[:, None] == cols[None, :]).astype(float)
    pick = lambda a: {"phi": base[a], "cls": cls[a], "pair": pair[a], "I": I[a], "D": D[a], "o": ev["o"][a], "w": ev["w"][a]}
    return {"train": pick(train), "test": pick(test)}


def _design(b, spec, lam):
    lc, ld, lu = lam
    parts = [b["phi"]]
    if spec[0]:
        parts.append(b["cls"] / np.sqrt(lc))
    if spec[1]:
        parts.append(b["pair"] / np.sqrt(lu))
    for on, k in ((spec[2], "I"), (spec[3], "D")):
        if on:
            parts.append(b[k] / np.sqrt(ld))
    return np.hstack(parts)


def fit_predict(fb, spec, lam):
    """Outcome probabilities (n_test, 3) of the gate fitted on fb['train'] with penalties lam = (class, descriptor, pair)."""
    with warnings.catch_warnings():
        # the weakest penalties may stop at max_iter; such fits score badly in tuning and are not selected
        warnings.simplefilter("ignore", ConvergenceWarning)
        m = LogisticRegression(C=1.0, max_iter=500, tol=1e-3).fit(_design(fb["train"], spec, lam), fb["train"]["o"],
                                                                  sample_weight=fb["train"]["w"])
    P = np.zeros((len(fb["test"]["o"]), 3))
    P[:, m.classes_] = m.predict_proba(_design(fb["test"], spec, lam))
    return P


def logloss(P, o, w):
    return float(np.average(-np.log(np.clip(P[np.arange(len(o)), o], 1e-6, 1)), weights=w))


def draws(rng, n=25):
    """The shared tuning budget: n random (class, descriptor, pair) penalty triples from the grid."""
    return [tuple(float(GRID[k]) for k in rng.integers(len(GRID), size=3)) for _ in range(n)]


def tune(blocks_by_fold, ev, tests, spec, lams, jobs=1):
    """Best penalties by pooled held-out multinomial log-loss. blocks_by_fold[f] = fold_blocks(...) of fold f whose test events
    are tests[f]. Returns (lam, held-out probabilities per fold, log-loss). Draws that differ only in unused groups are fitted once."""
    used = (spec[0], spec[2] or spec[3], spec[1])
    keyed = {}
    for lam in lams:
        keyed.setdefault(tuple(l if u else None for l, u in zip(lam, used)), lam)
    fits = Parallel(n_jobs=jobs)(delayed(lambda lam: [fit_predict(fb, spec, lam) for fb in blocks_by_fold])(lam)
                                 for lam in keyed.values())
    o = np.concatenate([ev["o"][t] for t in tests])
    w = np.concatenate([ev["w"][t] for t in tests])
    cands = [(lam, Ps, logloss(np.vstack(Ps), o, w)) for lam, Ps in zip(keyed.values(), fits)]
    return min(cands, key=lambda c: c[2])  # first minimum: earliest draw wins ties


def utility(ev, beta):
    """Per-event utility of accepting the fused label: correction - beta * negative flip."""
    return (ev["o"] == 1) - beta * (ev["o"] == 2)


def score(P, beta):
    """q_beta = c-hat - beta * h-hat."""
    return P[:, 1] - beta * P[:, 2]


def _score_boundaries(scores):
    """Scores in decreasing order and the attainable prefix sizes, including no overrides."""
    if not len(scores):
        raise ValueError("cannot select a threshold without development scores")
    order = np.argsort(-scores, kind="stable")
    ordered = scores[order]
    boundaries = np.r_[0, np.flatnonzero(ordered[:-1] > ordered[1:]) + 1, len(ordered)]
    return order, boundaries


def best_rate(scores, utilities):
    """Override rate of the scalar threshold that maximises development utility."""
    order, boundaries = _score_boundaries(scores)
    cumulative = np.r_[0.0, np.cumsum(utilities[order])]
    return int(boundaries[cumulative[boundaries].argmax()]) / len(scores)


def fit_threshold(scores, rate):
    """Select the cutoff nearest the target override rate, preferring fewer overrides on ties."""
    order, boundaries = _score_boundaries(scores)
    target = rate * len(scores)
    distance = np.abs(boundaries - target)
    accepted = boundaries[np.flatnonzero(np.isclose(distance, distance.min(), rtol=0, atol=1e-10))[0]]
    return float(scores[order[accepted - 1]]) if accepted else None


def apply_threshold(scores, threshold):
    """Apply a saved numeric cutoff. None represents a policy that always retains the incumbent."""
    return np.zeros(len(scores), dtype=bool) if threshold is None else scores >= threshold


def accept_top(s, rate):
    """Accept the top round(rate * n) events by score (ties broken by position)."""
    a = np.zeros(len(s), bool)
    a[np.argsort(-s, kind="stable")[: int(round(rate * len(s)))]] = True
    return a


def run_utility(ev, sel, accept, beta, T):
    """Per-recording utility U_r = T_r^-1 * sum of accepted event utilities, for every recording in T (dict rec -> rows)."""
    u = utility(ev, beta)[sel] * accept
    return np.array([u[ev["rec"][sel] == r].sum() / t for r, t in sorted(T.items())])


def strata(n_events, r_g, k=4):
    """Stratum id per pair: quartile of its event count crossed with its reliability flag (permutations stay inside strata)."""
    q = np.searchsorted(np.quantile(n_events, np.linspace(0, 1, k + 1)[1:-1]), n_events, side="right")
    return q * 2 + r_g.astype(int)


def permute_within(strata_of, rng):
    """Donor index per item: a random permutation inside each stratum."""
    donor = np.arange(len(strata_of))
    for s in np.unique(strata_of):
        m = np.flatnonzero(strata_of == s)
        donor[m] = m[rng.permutation(len(m))]
    return donor


def placebo_donors(ev, rng):
    """Shuffle observed unordered pairs within support strata, moving both directions together."""
    K = ev["K"]
    pairs, inverse, counts = np.unique(ev["key"], return_inverse=True, return_counts=True)
    reliable = np.bincount(inverse, weights=ev["phi"][:, 7]) >= 0.5 * counts
    donated_pairs = pairs[permute_within(strata(counts, reliable), rng)]
    first, second = np.divmod(pairs, K)
    donor_first, donor_second = np.divmod(donated_pairs, K)
    donor = np.arange(K * K)
    donor[pairs] = donated_pairs
    donor[second * K + first] = donor_second * K + donor_first
    return donor
