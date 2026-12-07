"""Simulation tests: each method is checked on synthetic data where the true answer is known.

Run:  python -m pytest -q tests
"""
import os, sys
import numpy as np
import pytest
from scipy import stats as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from abkit import stats as S, bayes as B, power as P, sequential as Q, uplift as U  # noqa: E402

RNG = np.random.default_rng(12345)


# ---------------------------------------------------------------- proportions
def test_newcombe_ci_has_nominal_coverage_at_low_rates():
    p0, p1, n, sims = 0.006, 0.012, 3000, 2000
    true = p1 - p0
    cover = 0
    for _ in range(sims):
        x1, x0 = RNG.binomial(n, p1), RNG.binomial(n, p0)
        r = S.prop_diff(x1, n, x0, n, ci="newcombe")
        cover += r["ci_low"] <= true <= r["ci_high"]
    assert 0.935 <= cover / sims <= 0.965


def test_ztest_false_positive_rate_is_alpha():
    p, n, sims = 0.01, 5000, 3000
    rej = sum(S.prop_diff(RNG.binomial(n, p), n, RNG.binomial(n, p), n)["p_value"] < 0.05 for _ in range(sims))
    assert 0.035 <= rej / sims <= 0.065


def test_holm_matches_statsmodels():
    from statsmodels.stats.multitest import multipletests
    p = np.array([0.01, 0.04, 0.03, 0.2, 0.001])
    assert np.allclose(S.holm(p), multipletests(p, method="holm")[1])


# ---------------------------------------------------------------- means and variance reduction
def _synthetic_pre_post(n=4000, effect=0.3):
    x = RNG.gamma(2.0, 1.0, n)                   # pre-period spend
    t = RNG.integers(0, 2, n)
    y = 0.8 * x + RNG.normal(0, 1, n) + effect * t
    return y, t, x


def test_cuped_is_unbiased_and_reduces_variance():
    effect, ests, vr = 0.3, [], []
    for _ in range(300):
        y, t, x = _synthetic_pre_post(effect=effect)
        r = S.cuped(y, t, x)
        ests.append(r["diff"]); vr.append(r["variance_reduction"])
    assert abs(np.mean(ests) - effect) < 0.01                       # unbiased
    # theory: reduction = corr(y, x)^2 = 0.64*2 / (0.64*2 + 1) = 0.56
    assert 0.5 < np.mean(vr) < 0.62


def test_lin_adjustment_agrees_with_cuped_for_one_covariate():
    y, t, x = _synthetic_pre_post()
    a, b = S.cuped(y, t, x), S.lin_adjusted(y, t, x)
    assert abs(a["diff"] - b["diff"]) < 0.02
    assert abs(a["se"] / b["se"] - 1) < 0.05


def test_cuped_ci_coverage():
    effect, cover = 0.3, 0
    for _ in range(400):
        y, t, x = _synthetic_pre_post(effect=effect)
        r = S.cuped(y, t, x)
        cover += r["ci_low"] <= effect <= r["ci_high"]
    assert 0.92 <= cover / 400 <= 0.975


def test_delta_method_se_matches_bootstrap():
    n = 5000
    visits = RNG.poisson(0.5, (2, n))
    spend = visits * RNG.gamma(2, 20, (2, n))
    r = S.ratio_delta(spend[1], visits[1], spend[0], visits[0])
    boots = []
    for _ in range(600):
        i, j = RNG.integers(0, n, n), RNG.integers(0, n, n)
        boots.append(spend[1][i].sum() / visits[1][i].sum() - spend[0][j].sum() / visits[0][j].sum())
    assert abs(r["se"] / np.std(boots) - 1) < 0.1


def test_welch_matches_scipy():
    a, b = RNG.exponential(2, 300), RNG.exponential(2.5, 500)
    assert np.isclose(S.welch(a, b)["p_value"], st.ttest_ind(a, b, equal_var=False).pvalue)


# ---------------------------------------------------------------- bayes
def test_bayes_identical_groups_is_a_coin_flip():
    r = B.beta_binomial(100, 10000, 100, 10000, seed=1)
    assert abs(r["prob_1_better"] - 0.5) < 0.01


def test_bayes_agrees_with_frequentist_direction():
    r = B.beta_binomial(267, 21307, 122, 21306)
    assert r["prob_1_better"] > 0.999


# ---------------------------------------------------------------- power
def test_power_formula_matches_simulation():
    p0, p1, n, sims = 0.006, 0.009, 15000, 2000
    hits = sum(S.prop_diff(RNG.binomial(n, p1), n, RNG.binomial(n, p0), n)["p_value"] < 0.05 for _ in range(sims))
    assert abs(hits / sims - P.power_two_prop(p0, p1, n)) < 0.035


def test_mde_and_sample_size_are_inverse():
    p0 = 0.0057
    d = P.mde_two_prop(p0, 21306)
    assert abs(P.power_two_prop(p0, p0 + d, 21306) - 0.8) < 1e-6
    assert abs(P.n_two_prop(p0, p0 + d) - 21306) <= 2


# ---------------------------------------------------------------- sequential
def test_naive_peeking_inflates_false_positives_but_msprt_does_not():
    r = Q.simulate_peeking(0.05, 0.05, n_max=4000, n_looks=20, sims=1500, seed=3)
    assert r["naive_peek"] > 0.10            # roughly 2-5x the nominal 5%
    assert r["msprt"] <= 0.06
    assert 0.03 <= r["fixed"] <= 0.07


# ---------------------------------------------------------------- uplift
def _synthetic_uplift(n=20000):
    X = RNG.normal(size=(n, 4))
    t = RNG.integers(0, 2, n)
    base = 1 / (1 + np.exp(-(-3 + 0.5 * X[:, 1])))
    true_tau = np.where(X[:, 0] > 0, 0.06, 0.0)            # only half the customers respond
    y = (RNG.random(n) < base + true_tau * t).astype(int)
    return X, y, t, true_tau


@pytest.mark.parametrize("learner", ["T", "X"])
def test_uplift_learners_recover_who_responds(learner):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    X, y, t, true_tau = _synthetic_uplift()
    clf = HistGradientBoostingClassifier(max_depth=3, max_iter=100, learning_rate=0.05)
    reg = HistGradientBoostingRegressor(max_depth=3, max_iter=100, learning_rate=0.05)
    tau = U.cross_fit_uplift(X, y, t, learner=learner, clf=clf, reg=reg, seed=0)
    assert np.corrcoef(tau, true_tau)[0, 1] > 0.4
    assert U.qini_coefficient(y, t, tau) > 0.5 * U.qini_coefficient(y, t, true_tau)
    assert U.qini_coefficient(y, t, tau) > 0


def test_policy_value_is_unbiased_in_randomised_data():
    n = 30000
    arm = RNG.integers(0, 3, n)
    means = np.array([0.01, 0.02, 0.015])
    y = (RNG.random(n) < means[arm]).astype(float)
    for a in range(3):
        v = U.policy_value(y, arm, np.full(n, a), {0: 1 / 3, 1: 1 / 3, 2: 1 / 3})
        assert abs(v - means[a]) < 0.004
