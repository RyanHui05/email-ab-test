"""Bayesian analysis of conversion rates with independent Beta-Binomial models."""
from __future__ import annotations

import numpy as np


def beta_binomial(x1, n1, x0, n0, prior=(1.0, 1.0), draws=200_000, seed=0):
    """Posterior summaries for p1 - p0 with Beta(a, b) priors (default uniform).

    Returns P(p1 > p0), a 95% credible interval for the difference and the relative lift, and the
    expected loss of shipping the treatment (E[max(p0 - p1, 0)]): the conversion rate we expect to give
    up if we ship it and it is actually worse. A common decision rule ships when expected loss falls
    below a small 'threshold of caring'.
    """
    a, b = prior
    rng = np.random.default_rng(seed)
    s1 = rng.beta(a + x1, b + n1 - x1, draws)
    s0 = rng.beta(a + x0, b + n0 - x0, draws)
    d = s1 - s0
    lift = s1 / s0 - 1
    return {"prob_1_better": float((d > 0).mean()),
            "diff_mean": float(d.mean()), "diff_ci_low": float(np.percentile(d, 2.5)), "diff_ci_high": float(np.percentile(d, 97.5)),
            "lift_median": float(np.median(lift)), "lift_ci_low": float(np.percentile(lift, 2.5)), "lift_ci_high": float(np.percentile(lift, 97.5)),
            "expected_loss_ship_1": float(np.maximum(-d, 0).mean()), "expected_loss_keep_0": float(np.maximum(d, 0).mean())}
