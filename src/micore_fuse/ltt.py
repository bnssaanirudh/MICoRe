"""Learn-then-Test risk control (proposal section 7; protocol section 8): p-values and fixed-sequence testing."""
import math

from scipy.stats import binom


def p_binomial(k, n, alpha):
    """Exact binomial tail for the unsafe null P(run harm) >= alpha, after k harmful runs out of n."""
    return float(binom.cdf(k, n, alpha))


def p_hoeffding(mean_loss, n, alpha):
    """Hoeffding p-value for the unsafe null E[L] >= alpha, losses in [0, 1]."""
    return math.exp(-2 * n * (alpha - mean_loss) ** 2) if mean_loss < alpha else 1.0


def p_hoeffding_bentkus(mean_loss, n, alpha):
    """Hoeffding-Bentkus p-value for the unsafe null E[L] >= alpha, losses in [0, 1] (Learn then Test, Angelopoulos et al.)."""
    a = min(mean_loss, alpha)
    h = a * math.log(a / alpha) + (1 - a) * math.log((1 - a) / (1 - alpha)) if a > 0 else -math.log(1 - alpha)
    return float(min(math.exp(-n * h), math.e * binom.cdf(math.ceil(n * mean_loss), n, alpha)))


def fixed_sequence(pvals, delta):
    """Thresholds ordered from conservative to permissive: index of the last one rejected before the first non-rejection
    (-1 = no certificate, keep the incumbent)."""
    last = -1
    for m, p in enumerate(pvals):
        if p > delta:
            break
        last = m
    return last
