"""Why 'peeking' at an A/B test inflates false positives, and an always-valid alternative.

The mixture sequential probability ratio test (mSPRT; Johari, Pekelis & Walsh, 2017) gives a
statistic that can be checked after every new observation: stopping the first time it exceeds
1/alpha keeps the false-positive rate at or below alpha.
"""
from __future__ import annotations

import numpy as np
from scipy import stats as st


def msprt_lambda(diff, n, sigma2, tau2):
    """mSPRT statistic for a difference in means with n observations per group.

    diff   : running estimate of mean_1 - mean_0
    sigma2 : per-observation variance in each group (plug-in estimate)
    tau2   : variance of the normal mixing distribution over the effect size (a tuning choice;
             set it near the square of the effect sizes you care about)
    """
    v = 2 * sigma2
    return np.sqrt(v / (v + n * tau2)) * np.exp(n * n * tau2 * diff * diff / (2 * v * (v + n * tau2)))


def simulate_peeking(p0, p1, n_max, n_looks, sims=2000, alpha=0.05, tau2=None, seed=0):
    """Monte-Carlo: binary outcomes arrive in pairs; analyse at `n_looks` evenly spaced looks.

    Returns the share of simulated experiments that ever declare significance under:
      fixed      - a single test at n_max (the planned design)
      naive_peek - a z-test at every look, stop at the first p < alpha
      msprt      - stop the first time the mSPRT statistic >= 1/alpha
    plus the average sample size at stopping for each rule (n_max if it never stops).
    With p1 == p0 these shares are false-positive rates; otherwise they are power.
    """
    rng = np.random.default_rng(seed)
    looks = np.unique(np.linspace(n_max / n_looks, n_max, n_looks).astype(int))
    if tau2 is None:
        tau2 = (0.5 * p0) ** 2                      # effects of roughly half the base rate
    za = st.norm.ppf(1 - alpha / 2)
    res = {"fixed": 0, "naive_peek": 0, "msprt": 0}
    stop_n = {"naive_peek": [], "msprt": []}
    for _ in range(sims):
        c1 = np.cumsum(rng.random(n_max) < p1)
        c0 = np.cumsum(rng.random(n_max) < p0)
        peek_stop = msprt_stop = None
        for n in looks:
            m1, m0 = c1[n - 1] / n, c0[n - 1] / n
            pp = (m1 + m0) / 2
            if pp <= 0 or pp >= 1:
                continue
            se = np.sqrt(2 * pp * (1 - pp) / n)
            if peek_stop is None and abs(m1 - m0) / se > za:
                peek_stop = n
            if msprt_stop is None and msprt_lambda(m1 - m0, n, pp * (1 - pp), tau2) >= 1 / alpha:
                msprt_stop = n
        m1, m0 = c1[-1] / n_max, c0[-1] / n_max
        pp = (m1 + m0) / 2
        if 0 < pp < 1 and abs(m1 - m0) / np.sqrt(2 * pp * (1 - pp) / n_max) > za:
            res["fixed"] += 1
        res["naive_peek"] += peek_stop is not None
        res["msprt"] += msprt_stop is not None
        stop_n["naive_peek"].append(peek_stop or n_max)
        stop_n["msprt"].append(msprt_stop or n_max)
    out = {k: v / sims for k, v in res.items()}
    out.update({f"avg_n_{k}": float(np.mean(v)) for k, v in stop_n.items()})
    return out


def msprt_path(y1, y0, tau2, sigma2=None):
    """Always-valid p-value path for two streams of outcomes observed in pairs (same length)."""
    y1, y0 = np.asarray(y1, float), np.asarray(y0, float)
    n = np.arange(1, len(y1) + 1)
    diff = np.cumsum(y1) / n - np.cumsum(y0) / n
    if sigma2 is None:
        pooled = (np.cumsum(y1) + np.cumsum(y0)) / (2 * n)
        sigma2 = np.maximum(pooled * (1 - pooled), 1e-12)       # Bernoulli plug-in
    lam = msprt_lambda(diff, n, sigma2, tau2)
    p_always = np.minimum.accumulate(np.minimum(1.0, 1.0 / np.maximum(lam, 1e-300)))
    return n, diff, p_always
