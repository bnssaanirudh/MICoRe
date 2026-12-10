"""Recording-clustered bootstrap (docs/protocol.md section 6, Intervals) and Holm correction (Amendment 6)."""
import numpy as np


def cluster_boot(diff, strat, rng, n=10_000):
    """Bootstrap means of per-recording values `diff`. Recordings are resampled within their class only where the class has
    more than one recording; single-recording classes are pooled and resampled together (a stratum of one always redraws
    the same recording, which would give a zero-width interval)."""
    uniq, counts = np.unique(strat, return_counts=True)
    groups = [np.flatnonzero(strat == s) for s, c in zip(uniq, counts) if c > 1]
    singles = np.flatnonzero(np.isin(strat, uniq[counts == 1]))
    if len(singles):
        groups.append(singles)
    return np.array([np.concatenate([diff[rng.choice(m, len(m))] for m in groups]).mean() for _ in range(n)])


def two_sided_p(dist):
    return float(min(1.0, 2 * min((dist <= 0).mean(), (dist >= 0).mean())))


def holm(pvals):
    """Holm step-down adjusted p-values, in the original order."""
    adj, running, m = np.empty(len(pvals)), 0.0, len(pvals)
    for rank, i in enumerate(np.argsort(pvals)):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(running, 1.0)
    return adj.tolist()
