"""Heterogeneous treatment effects ("uplift"): who is actually moved by the treatment?

Predictions are cross-fitted (every customer is scored by models that never saw them), so the
Qini curves and policy values computed from them are honest out-of-sample estimates.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold


def _fit_predict(model, X_tr, y_tr, X_te, proba=True):
    m = clone(model).fit(X_tr, y_tr)
    return m.predict_proba(X_te)[:, 1] if proba else m.predict(X_te)


def cross_fit_uplift(X, y, t, learner="T", clf=None, reg=None, n_splits=5, seed=0):
    """Out-of-fold uplift scores tau(x) = P(y=1 | x, treated) - P(y=1 | x, control).

    learner='T': separate outcome models for treated and control; tau = mu1 - mu0.
    learner='X': Kunzel et al. (2019). Impute individual effects with the other arm's outcome model,
                 regress them on x within each arm, and blend with the propensity (0.5 here).
    learner='S': one model with t as a feature; tau = f(x, 1) - f(x, 0).
    """
    X, y, t = np.asarray(X, float), np.asarray(y, int), np.asarray(t, int)
    tau = np.zeros(len(y))
    strata = y * 2 + t
    for tr, te in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(X, strata):
        Xtr, ytr, ttr, Xte = X[tr], y[tr], t[tr], X[te]
        if learner == "T":
            tau[te] = _fit_predict(clf, Xtr[ttr == 1], ytr[ttr == 1], Xte) - _fit_predict(clf, Xtr[ttr == 0], ytr[ttr == 0], Xte)
        elif learner == "S":
            m = clone(clf).fit(np.column_stack([Xtr, ttr]), ytr)
            tau[te] = m.predict_proba(np.column_stack([Xte, np.ones(len(te))]))[:, 1] - m.predict_proba(np.column_stack([Xte, np.zeros(len(te))]))[:, 1]
        elif learner == "X":
            m1 = clone(clf).fit(Xtr[ttr == 1], ytr[ttr == 1])
            m0 = clone(clf).fit(Xtr[ttr == 0], ytr[ttr == 0])
            d1 = ytr[ttr == 1] - m0.predict_proba(Xtr[ttr == 1])[:, 1]      # treated: observed - predicted control outcome
            d0 = m1.predict_proba(Xtr[ttr == 0])[:, 1] - ytr[ttr == 0]      # control: predicted treated outcome - observed
            g1 = clone(reg).fit(Xtr[ttr == 1], d1).predict(Xte)
            g0 = clone(reg).fit(Xtr[ttr == 0], d0).predict(Xte)
            e = ttr.mean()
            tau[te] = e * g0 + (1 - e) * g1
        else:
            raise ValueError(learner)
    return tau


def qini_curve(y, t, score, n_points=100):
    """Qini curve: incremental responders gained by treating the top fraction of customers by score.

    Q(k) = R_t(k) - R_c(k) * N_t(k) / N_c(k), where R and N are responders and customers among the top k
    (by score) in each arm. Returns (fraction treated, Q as a share of all customers).
    """
    y, t, score = np.asarray(y, float), np.asarray(t, int), np.asarray(score, float)
    order = np.argsort(-score, kind="stable")
    y, t = y[order], t[order]
    rt, rc = np.cumsum(y * t), np.cumsum(y * (1 - t))
    nt, nc = np.cumsum(t), np.cumsum(1 - t)
    q = rt - rc * np.divide(nt, nc, out=np.zeros_like(nt, dtype=float), where=nc > 0)
    idx = np.unique(np.linspace(0, len(y) - 1, n_points).astype(int))
    frac = (idx + 1) / len(y)
    return np.concatenate([[0], frac]), np.concatenate([[0], q[idx] / len(y)])


def qini_coefficient(y, t, score):
    """Area between the model's Qini curve and the random-targeting line (higher = better ranking)."""
    f, q = qini_curve(y, t, score, n_points=200)
    random_line = q[-1] * f
    return float(np.trapezoid(q - random_line, f))


def uplift_by_group(y, t, score, n_groups=10):
    """Observed effect (treated rate - control rate) within score deciles, highest scores first."""
    import pandas as pd
    df = pd.DataFrame({"y": y, "t": t, "s": score})
    df["group"] = pd.qcut(df["s"].rank(method="first", ascending=False), n_groups, labels=range(1, n_groups + 1))
    g = df.groupby("group", observed=True)
    out = pd.DataFrame({
        "customers": g.size(),
        "mean_predicted_uplift": g["s"].mean(),
        "treated_rate": g.apply(lambda d: d.loc[d.t == 1, "y"].mean()),
        "control_rate": g.apply(lambda d: d.loc[d.t == 0, "y"].mean()),
    })
    out["observed_uplift"] = out["treated_rate"] - out["control_rate"]
    return out


def policy_value(y, arm, policy_arm, propensity):
    """Inverse-propensity estimate of the average outcome if every customer got `policy_arm`.

    In a randomised experiment the propensities are known (here 1/3 per arm), so this is unbiased:
    mean( 1{arm == policy} * y / P(arm) ).
    """
    y, arm, pol = np.asarray(y, float), np.asarray(arm), np.asarray(policy_arm)
    p = np.array([propensity[a] for a in arm])
    return float(np.mean((arm == pol) * y / p))


def policy_value_ci(y, arm, policy_arm, propensity, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    y, arm, pol = np.asarray(y, float), np.asarray(arm), np.asarray(policy_arm)
    p = np.array([propensity[a] for a in arm])
    contrib = (arm == pol) * y / p
    boots = [contrib[rng.integers(0, len(y), len(y))].mean() for _ in range(B)]
    return float(contrib.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
