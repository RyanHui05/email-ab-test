"""Power, sample size and minimum detectable effect."""
from __future__ import annotations

import numpy as np
from scipy import stats as st
from scipy.optimize import brentq


def power_two_prop(p0, p1, n_per_group, alpha=0.05):
    """Power of a two-sided two-proportion z-test (unpooled variance under the alternative)."""
    z = st.norm.ppf(1 - alpha / 2)
    pbar = (p0 + p1) / 2
    se0 = np.sqrt(2 * pbar * (1 - pbar) / n_per_group)
    se1 = np.sqrt((p0 * (1 - p0) + p1 * (1 - p1)) / n_per_group)
    d = abs(p1 - p0)
    return st.norm.cdf((d - z * se0) / se1) + st.norm.cdf((-d - z * se0) / se1)


def n_two_prop(p0, p1, alpha=0.05, power=0.8):
    """Customers needed per group to detect p0 -> p1."""
    za, zb = st.norm.ppf(1 - alpha / 2), st.norm.ppf(power)
    pbar = (p0 + p1) / 2
    n = (za * np.sqrt(2 * pbar * (1 - pbar)) + zb * np.sqrt(p0 * (1 - p0) + p1 * (1 - p1))) ** 2 / (p1 - p0) ** 2
    return int(np.ceil(n))


def mde_two_prop(p0, n_per_group, alpha=0.05, power=0.8):
    """Smallest absolute lift detectable with the given power."""
    return brentq(lambda d: power_two_prop(p0, p0 + d, n_per_group, alpha) - power, 1e-7, 1 - p0 - 1e-7)


def n_means(sd, delta, alpha=0.05, power=0.8, variance_reduction=0.0):
    """Per-group n to detect a difference in means `delta`; CUPED shrinks variance by `variance_reduction`."""
    za, zb = st.norm.ppf(1 - alpha / 2), st.norm.ppf(power)
    var = sd * sd * (1 - variance_reduction)
    return int(np.ceil(2 * var * (za + zb) ** 2 / delta ** 2))


def simulated_power_means(control_values, lift_fn, n_per_group, sims=1000, alpha=0.05, seed=0):
    """Simulation power for a skewed metric (e.g. spend, 99% zeros) where normal formulas may mislead.

    Each simulation resamples control customers for both groups, applies `lift_fn` to the treatment
    sample, and runs a Welch t-test. Returns the share of simulations with p < alpha.
    """
    rng = np.random.default_rng(seed)
    v = np.asarray(control_values, float)
    hits = 0
    for _ in range(sims):
        a = v[rng.integers(0, len(v), n_per_group)]
        b = lift_fn(v[rng.integers(0, len(v), n_per_group)], rng)
        hits += st.ttest_ind(b, a, equal_var=False).pvalue < alpha
    return hits / sims
