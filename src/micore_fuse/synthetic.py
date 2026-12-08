"""Gaussian synthetic worlds with known information content (docs/protocol.md section 8).

K classes share one covariance. X_S | k ~ N(mu_k, I); X_G = B X_S + eta_k + eps, eps ~ N(0, I).
Class pairs with equal eta form the null group: G adds nothing for them (Delta D = 0).
"""
import math
from dataclasses import dataclass

import numpy as np

DS, DG = 3, 2  # dimensions of X_S and X_G


@dataclass(frozen=True)
class World:
    mu: np.ndarray   # (K, DS) class means of X_S
    eta: np.ndarray  # (K, DG) class offsets of X_G given X_S
    B: np.ndarray    # (DG, DS)

    @property
    def K(self):
        return len(self.mu)


def bayes_error(D):
    """Equal-prior Bayes error of two Gaussian classes whose KL divergence is D: Phi(-sqrt(D/2))."""
    return 0.5 * math.erfc(math.sqrt(D / 2) / math.sqrt(2))


def shrinkage_risk(n, sigma2, tau2):
    """Bayes risk of the posterior mean of a pair effect with prior variance tau2 and n observations of variance sigma2."""
    return sigma2 * tau2 / (n * tau2 + sigma2)


def make_world(rng, K, d_s, d_g, het=1.0, n_null=1):
    """d_s, d_g: exact mean over pairs of the baseline KL D_S and the incremental KL Delta D.

    het: log-sd of per-class offset scales; larger values spread Delta D across pairs.
    n_null: number of class pairs (2m, 2m+1) that share eta, so their Delta D is exactly 0.
    """
    iu = np.triu_indices(K, 1)
    mu = rng.standard_normal((K, DS))
    mu *= math.sqrt(d_s / np.mean(0.5 * ((mu[iu[0]] - mu[iu[1]]) ** 2).sum(1)))
    eta = rng.standard_normal((K, DG)) * np.exp(het * rng.standard_normal(K))[:, None]
    for m in range(n_null):
        eta[2 * m + 1] = eta[2 * m]
    eta *= math.sqrt(d_g / np.mean(0.5 * ((eta[iu[0]] - eta[iu[1]]) ** 2).sum(1)))
    return World(mu, eta, 0.5 * rng.standard_normal((DG, DS)))


def joint(w):
    """Class means (K, DS+DG) and the shared covariance of (X_S, X_G)."""
    S = np.block([[np.eye(DS), w.B.T], [w.B, w.B @ w.B.T + np.eye(DG)]])
    return np.hstack([w.mu, w.mu @ w.B.T + w.eta]), S


def pair_table(w):
    """Unordered pairs i<j with analytic D_S, D_full and Delta D = v'C^-1 v / 2 (proposal section 6.2 formula)."""
    m, S = joint(w)
    i, j = np.triu_indices(w.K, 1)
    d = m[j] - m[i]
    ds, dg = d[:, :DS], d[:, DS:]
    A = S[DS:, :DS] @ np.linalg.inv(S[:DS, :DS])
    C = S[DS:, DS:] - A @ S[:DS, DS:]
    v = dg - ds @ A.T
    return {
        "i": i, "j": j,
        "D_S": 0.5 * np.einsum("pa,ab,pb->p", ds, np.linalg.inv(S[:DS, :DS]), ds),
        "D_full": 0.5 * np.einsum("pa,ab,pb->p", d, np.linalg.inv(S), d),
        "dD": 0.5 * np.einsum("pa,ab,pb->p", v, np.linalg.inv(C), v),
    }


def descriptor(dD, c, rng):
    """Noisy statistical descriptor: Delta D + c * sd(Delta D) * N(0,1), clipped at 0. c in {0, 0.5, 1}."""
    return np.maximum(dD + c * dD.std() * rng.standard_normal(len(dD)), 0.0)


def sample(w, y, rng):
    """One (X_S, X_G) draw per label in y."""
    xs = w.mu[y] + rng.standard_normal((len(y), DS))
    return xs, xs @ w.B.T + w.eta[y] + rng.standard_normal((len(y), DG))


def identity_check(w, i, j, n, rng):
    """Monte Carlo against the closed forms for classes i, j: Delta D, D_full, and the Bayes errors on S and on S∪G.

    Each entry is (analytic, Monte Carlo, standard error).
    """
    m, S = joint(w)
    P, Ps = np.linalg.inv(S), np.linalg.inv(S[:DS, :DS])
    t = pair_table(w)
    k = int(np.flatnonzero((t["i"] == min(i, j)) & (t["j"] == max(i, j)))[0])

    def llr(x, mi, mj, prec):  # log p_j(x) / p_i(x)
        a, b = x - mi, x - mj
        return 0.5 * (np.einsum("na,ab,nb->n", a, prec, a) - np.einsum("na,ab,nb->n", b, prec, b))

    def draw(c):
        return m[c] + rng.standard_normal((n, len(m[c]))) @ np.linalg.cholesky(S).T

    xj, xi = draw(j), draw(i)
    full_j, full_i = llr(xj, m[i], m[j], P), llr(xi, m[i], m[j], P)
    s_j, s_i = llr(xj[:, :DS], m[i, :DS], m[j, :DS], Ps), llr(xi[:, :DS], m[i, :DS], m[j, :DS], Ps)
    # KL(P_j || P_i) is the mean log-likelihood ratio under P_j; S∪G minus S is the incremental KL
    inc = full_j - s_j
    err = lambda lj, li: 0.5 * ((lj < 0).mean() + (li > 0).mean())
    se_err = lambda p: math.sqrt(p * (1 - p) / (2 * n))
    # the pair table is ordered i<j; D is symmetric for equal covariances
    D_full, D_S = t["D_full"][k], t["D_S"][k]
    e_full, e_s = err(full_j, full_i), err(s_j, s_i)
    return {
        "dD": (t["dD"][k], inc.mean(), inc.std() / math.sqrt(n)),
        "D_full": (D_full, full_j.mean(), full_j.std() / math.sqrt(n)),
        "bayes_full": (bayes_error(D_full), e_full, se_err(bayes_error(D_full))),
        "bayes_S": (bayes_error(D_S), e_s, se_err(bayes_error(D_S))),
    }


def simulate_shrinkage(rng, n, sigma2, tau0_2, r2, reps, pairs=100):
    """Risk of the pair-effect posterior mean with and without a descriptor explaining a share r2 of the between-pair variance.

    Returns per-replication mean squared errors (with descriptor, without), each shape (reps,).
    """
    gamma, tau_d2 = math.sqrt(r2 * tau0_2), tau0_2 * (1 - r2)
    d = rng.standard_normal((reps, pairs))
    mu = gamma * d + math.sqrt(tau_d2) * rng.standard_normal((reps, pairs))
    ybar = mu + math.sqrt(sigma2 / max(n, 1)) * rng.standard_normal((reps, pairs))
    w_d, w_0 = n * tau_d2 / (n * tau_d2 + sigma2), n * tau0_2 / (n * tau0_2 + sigma2)
    with_d = gamma * d + w_d * (ybar - gamma * d)
    return ((with_d - mu) ** 2).mean(1), ((w_0 * ybar - mu) ** 2).mean(1)
