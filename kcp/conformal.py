"""Split conformal prediction (textbook Ch. 4 and Ch. 8)."""
import numpy as np


def conformal_quantile(scores, alpha):
    """Q_{1-alpha}: the ceil((n+1)(1-alpha))-th smallest score (paper Prop. 1).

    Returns +inf if n is too small for the requested level, and 0 for alpha >= 1.
    """
    s = np.sort(np.asarray(scores, dtype=float))
    n = len(s)
    if alpha >= 1:
        return 0.0
    q = int(np.ceil((n + 1) * (1 - alpha)))
    if q > n:
        return np.inf
    if q < 1:
        return 0.0
    return s[q - 1]


def one_step_margins(one_step_scores, alpha, N, L=1.0):
    """Paper's tightening: the same one-step margin Delta = L Q at every step."""
    return np.full(N, L * conformal_quantile(one_step_scores, alpha))


def horizon_margins(multi_step_scores, alpha, L=1.0, sigma=None):
    """Textbook Ch. 8, Option B: one normalised max-score per episode.

    multi_step_scores: (n_episodes, N) array of i-step errors.
    Gives P(err_i <= Delta_i for all i = 1..N) >= 1 - alpha jointly.
    sigma (per-step scales) should come from a separate split; if None we use
    the per-step median of the given scores (slightly optimistic but simple).
    """
    S = np.asarray(multi_step_scores)
    if sigma is None:
        sigma = np.median(S, axis=0) + 1e-9
    s = np.max(S / sigma, axis=1)
    return L * sigma * conformal_quantile(s, alpha)
