"""Frequentist estimators for two-group comparisons.

All functions return plain dicts so results can be put straight into a DataFrame.
Conventions: group 1 = treatment, group 0 = control; differences are treatment - control.
"""
from __future__ import annotations

import numpy as np
from scipy import stats as st

Z975 = st.norm.ppf(0.975)


# ----------------------------------------------------------------------------- experiment checks
def srm_test(counts, expected_share=None):
    """Sample-ratio-mismatch test: chi-square of observed group sizes vs the designed allocation."""
    counts = np.asarray(counts, dtype=float)
    share = np.full(len(counts), 1 / len(counts)) if expected_share is None else np.asarray(expected_share, float)
    res = st.chisquare(counts, counts.sum() * share / share.sum())
    return {"chi2": res.statistic, "p_value": res.pvalue}


def smd(x1, x0):
    """Standardised mean difference (difference in means / pooled SD). |SMD| < 0.1 is the usual balance rule."""
    x1, x0 = np.asarray(x1, float), np.asarray(x0, float)
    sd = np.sqrt((x1.var(ddof=1) + x0.var(ddof=1)) / 2)
    return 0.0 if sd == 0 else (x1.mean() - x0.mean()) / sd


# ----------------------------------------------------------------------------- proportions
def wilson_ci(x, n, z=Z975):
    p = x / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def prop_diff(x1, n1, x0, n0, ci="newcombe"):
    """Difference in proportions with a 95% CI and a pooled two-proportion z-test.

    ci='newcombe' : Newcombe hybrid score interval (built from Wilson intervals). Better coverage than
                    Wald when rates are near 0, which is the case for conversion (~1%).
    ci='wald'     : textbook p1-p0 +/- 1.96*SE.
    """
    p1, p0 = x1 / n1, x0 / n0
    d = p1 - p0
    if ci == "wald":
        se = np.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)
        lo, hi = d - Z975 * se, d + Z975 * se
    elif ci == "newcombe":
        l1, u1 = wilson_ci(x1, n1)
        l0, u0 = wilson_ci(x0, n0)
        lo = d - np.sqrt((p1 - l1) ** 2 + (u0 - p0) ** 2)
        hi = d + np.sqrt((u1 - p1) ** 2 + (p0 - l0) ** 2)
    else:
        raise ValueError(ci)
    pp = (x1 + x0) / (n1 + n0)
    se0 = np.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n0))
    z = d / se0 if se0 > 0 else 0.0
    return {"rate_1": p1, "rate_0": p0, "diff": d, "ci_low": lo, "ci_high": hi,
            "rel_lift": p1 / p0 - 1 if p0 > 0 else np.nan, "z": z, "p_value": 2 * st.norm.sf(abs(z)),
            "cohens_h": 2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p0))}


# ----------------------------------------------------------------------------- means
def welch(y1, y0):
    """Difference in means, Welch t-test and 95% CI (no equal-variance assumption)."""
    y1, y0 = np.asarray(y1, float), np.asarray(y0, float)
    v1, v0, n1, n0 = y1.var(ddof=1), y0.var(ddof=1), len(y1), len(y0)
    se = np.sqrt(v1 / n1 + v0 / n0)
    df = (v1 / n1 + v0 / n0) ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v0 / n0) ** 2 / (n0 - 1))
    d = y1.mean() - y0.mean()
    t = st.t.ppf(0.975, df)
    return {"mean_1": y1.mean(), "mean_0": y0.mean(), "diff": d, "se": se, "ci_low": d - t * se, "ci_high": d + t * se,
            "p_value": 2 * st.t.sf(abs(d / se), df) if se > 0 else 1.0}


def bootstrap_diff(y1, y0, B=4000, stat=np.mean, seed=0):
    """Percentile bootstrap CI for stat(y1) - stat(y0), resampling each group independently."""
    rng = np.random.default_rng(seed)
    y1, y0 = np.asarray(y1, float), np.asarray(y0, float)
    out = np.empty(B)
    for b in range(B):
        out[b] = stat(y1[rng.integers(0, len(y1), len(y1))]) - stat(y0[rng.integers(0, len(y0), len(y0))])
    return {"diff": stat(y1) - stat(y0), "ci_low": np.percentile(out, 2.5), "ci_high": np.percentile(out, 97.5), "draws": out}


def permutation_test(y1, y0, B=4000, seed=0):
    """Two-sided permutation p-value for the difference in means."""
    rng = np.random.default_rng(seed)
    y = np.concatenate([np.asarray(y1, float), np.asarray(y0, float)])
    n1 = len(y1)
    obs = y[:n1].mean() - y[n1:].mean()
    cnt = 0
    for _ in range(B):
        rng.shuffle(y)
        cnt += abs(y[:n1].mean() - y[n1:].mean()) >= abs(obs)
    return (cnt + 1) / (B + 1)


# ----------------------------------------------------------------------------- ratio metrics
def ratio_delta(num1, den1, num0, den0):
    """Difference of ratio metrics, e.g. revenue per visit = sum(spend)/sum(visits), per group.

    The unit of randomisation is the customer, not the visit, so visits are not independent draws;
    the delta method gives the variance of mean(num)/mean(den) from customer-level data.
    """
    def one(num, den):
        num, den = np.asarray(num, float), np.asarray(den, float)
        n, mx, my = len(num), den.mean(), num.mean()
        r = my / mx
        var = (num.var(ddof=1) - 2 * r * np.cov(num, den, ddof=1)[0, 1] + r * r * den.var(ddof=1)) / (n * mx * mx)
        return r, var
    r1, v1 = one(num1, den1)
    r0, v0 = one(num0, den0)
    se = np.sqrt(v1 + v0)
    d = r1 - r0
    return {"ratio_1": r1, "ratio_0": r0, "diff": d, "se": se, "ci_low": d - Z975 * se, "ci_high": d + Z975 * se,
            "p_value": 2 * st.norm.sf(abs(d / se))}


# ----------------------------------------------------------------------------- variance reduction
def cuped(y, t, x):
    """CUPED: subtract theta * (x - mean(x)) using a pre-experiment covariate x, then compare means.

    theta = cov(y, x) / var(x) estimated on the pooled sample. Because x is measured before
    randomisation, the adjustment does not bias the treatment effect but can shrink its variance
    by a factor of (1 - corr(y, x)^2).
    """
    y, t, x = np.asarray(y, float), np.asarray(t, int), np.asarray(x, float)
    theta = np.cov(y, x, ddof=1)[0, 1] / x.var(ddof=1)
    ya = y - theta * (x - x.mean())
    r = welch(ya[t == 1], ya[t == 0])
    raw = welch(y[t == 1], y[t == 0])
    r.update({"theta": theta, "se_unadjusted": raw["se"], "variance_reduction": 1 - (r["se"] / raw["se"]) ** 2})
    return r


def lin_adjusted(y, t, X):
    """Regression adjustment with treatment-by-covariate interactions (Lin, 2013) and HC2 robust SEs.

    y ~ t + Xc + t:Xc with covariates centred, so the coefficient on t is the average treatment effect.
    Valid under randomisation even if the linear model is wrong.
    """
    import statsmodels.api as sm
    y, t = np.asarray(y, float), np.asarray(t, float)
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    Xc = X - X.mean(axis=0)
    D = np.column_stack([np.ones_like(t), t, Xc, Xc * t[:, None]])
    fit = sm.OLS(y, D).fit(cov_type="HC2")
    d, se = fit.params[1], fit.bse[1]
    raw = welch(y[t == 1], y[t == 0])
    return {"diff": d, "se": se, "ci_low": d - Z975 * se, "ci_high": d + Z975 * se,
            "p_value": 2 * st.norm.sf(abs(d / se)), "se_unadjusted": raw["se"],
            "variance_reduction": 1 - (se / raw["se"]) ** 2}


# ----------------------------------------------------------------------------- multiplicity
def holm(pvals):
    """Holm step-down adjusted p-values (controls the family-wise error rate)."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj
