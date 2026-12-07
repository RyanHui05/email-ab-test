"""Build + execute notebooks/01_validity_and_primary_analysis.ipynb"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nbbuild import NB

nb = NB()
nb.md("""
# 1. Was the experiment valid, and what did the emails do?

**Experiment.** In 2008 an online retailer randomly assigned 64,000 customers who had bought in the past year to one of three groups: a men's-merchandise email, a women's-merchandise email, or no email (control). Visits, purchases and spend were tracked for the next two weeks. (Hillstrom MineThatData E-Mail Analytics challenge.)

**Analysis plan, fixed before looking at outcomes**

| | |
|---|---|
| Primary metric | conversion (made a purchase within two weeks) |
| Secondary metrics | website visit; spend per customer; spend per visit (ratio metric) |
| Comparisons | men's vs control, women's vs control, men's vs women's: Holm-corrected |
| Validity checks | sample-ratio test; covariate balance (standardised mean differences) |
| Estimators | Newcombe CI for rate differences; Welch + bootstrap for spend; delta method for the ratio metric; regression adjustment (CUPED / Lin) for precision; Bayesian beta-binomial as a cross-check |

All statistical functions come from `abkit/`, which is unit-tested on simulated data with known answers (`tests/`).
""")
nb.code("""
import sys, numpy as np, pandas as pd, matplotlib.pyplot as plt
sys.path.insert(0, '..')
from abkit import stats as S, bayes as B, hillstrom as H
from IPython.display import display
pd.options.display.float_format = '{:,.4f}'.format
from abkit import plotstyle as PS
PS.apply()
BLUE, ORANGE, GREY = PS.BLUE, PS.ORANGE, PS.GREY

df = H.load()
X = H.covariates(df)
print(df.shape, '| missing values:', int(df.isna().sum().sum()))
print('rows identical to another row on every column:', int(df.drop(columns=['arm']).duplicated().sum()),
      '(no customer ID exists, so these are kept as separate customers)')
print(df['arm'].value_counts().reindex(['control', 'mens', 'womens']).to_string())
df.head()
""")

nb.md("## 1.1 Validity checks\n### Sample ratio\nThe design was three equal groups. A large imbalance would mean broken randomisation or lost data, and every result after it would be suspect.")
nb.code("""
counts = df['arm'].value_counts().reindex(['control', 'mens', 'womens'])
srm = S.srm_test(counts.values)
print(f"chi-square = {srm['chi2']:.3f}, p = {srm['p_value']:.3f}  ->  {'no sample-ratio mismatch' if srm['p_value'] > 0.01 else 'MISMATCH'}")
""")
nb.md("### Covariate balance\nStandardised mean difference (SMD) of every pre-email variable between each email group and control. The usual rule of thumb is |SMD| < 0.1; with randomisation and ~21,000 per group we expect values near 0.01.")
nb.code("""
rows = []
for col in X.columns:
    for arm in ['mens', 'womens']:
        rows.append((col, arm, S.smd(X.loc[df.arm == arm, col], X.loc[df.arm == 'control', col])))
bal = pd.DataFrame(rows, columns=['covariate', 'arm', 'smd']).pivot(index='covariate', columns='arm', values='smd')
print(f'largest |SMD| across {len(bal)} covariates x 2 arms: {bal.abs().max().max():.4f}')
fig, ax = plt.subplots(figsize=(6.2, 5))
ax.scatter(bal['mens'], range(len(bal)), color=BLUE, label="men's vs control")
ax.scatter(bal['womens'], range(len(bal)), color=ORANGE, label="women's vs control", marker='s')
ax.axvline(0, color=PS.REF, lw=0.8); [ax.axvline(v, color=GREY, ls='--', lw=0.8) for v in (-0.1, 0.1)]
ax.set_yticks(range(len(bal))); ax.set_yticklabels(bal.index, fontsize=8); ax.set_xlabel('standardised mean difference')
ax.set_title('Covariate balance (dashed = |SMD| 0.1 rule of thumb)'); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig('../outputs/balance.png'); plt.show()
""")

nb.md("## 1.2 Results by group")
nb.code("""
summary = df.groupby('arm').agg(customers=('visit', 'size'), visit_rate=('visit', 'mean'), conversion_rate=('conversion', 'mean'),
                                spend_per_customer=('spend', 'mean'), buyers=('conversion', 'sum')).reindex(['control', 'mens', 'womens'])
display(summary)
""")

nb.md("""
## 1.3 Primary metric: conversion
Conversion is about 1%, so the textbook Wald interval can under-cover; the **Newcombe** interval (built from Wilson score intervals) is used as primary and Wald is shown for comparison (the coverage of both is checked by simulation in `tests/`). The relative lift's CI comes from a bootstrap.
""")
nb.code("""
PAIRS = [('mens', 'control'), ('womens', 'control'), ('mens', 'womens')]
def g(arm, col): return df.loc[df.arm == arm, col].to_numpy()

rows = []
for a, b in PAIRS:
    x1, n1, x0, n0 = g(a, 'conversion').sum(), (df.arm == a).sum(), g(b, 'conversion').sum(), (df.arm == b).sum()
    r = S.prop_diff(x1, n1, x0, n0, ci='newcombe'); w = S.prop_diff(x1, n1, x0, n0, ci='wald')
    bt = S.bootstrap_diff(g(a, 'conversion'), g(b, 'conversion'), B=3000, stat=np.mean, seed=1)
    rng = np.random.default_rng(2); y1, y0 = g(a, 'conversion'), g(b, 'conversion')
    rel = [y1[rng.integers(0, len(y1), len(y1))].mean() / y0[rng.integers(0, len(y0), len(y0))].mean() - 1 for _ in range(3000)]
    rows.append({'comparison': f'{a} vs {b}', 'rate_1': r['rate_1'], 'rate_0': r['rate_0'], 'diff_pp': 100 * r['diff'],
                 'newcombe_low_pp': 100 * r['ci_low'], 'newcombe_high_pp': 100 * r['ci_high'],
                 'wald_low_pp': 100 * w['ci_low'], 'wald_high_pp': 100 * w['ci_high'],
                 'rel_lift_pct': 100 * r['rel_lift'], 'rel_lift_low_pct': 100 * np.percentile(rel, 2.5), 'rel_lift_high_pct': 100 * np.percentile(rel, 97.5),
                 'cohens_h': r['cohens_h'], 'p_value': r['p_value']})
conv = pd.DataFrame(rows).set_index('comparison')
conv['p_holm'] = S.holm(conv['p_value'])
display(conv.T)
""")
nb.code("""
fig, ax = plt.subplots(figsize=(6.5, 3.4))
for i, (idx, r) in enumerate(conv.iterrows()):
    ax.errorbar(r.diff_pp, i, xerr=[[r.diff_pp - r.newcombe_low_pp], [r.newcombe_high_pp - r.diff_pp]], fmt='o', color=BLUE, capsize=5, ms=7)
    ax.text(r.newcombe_high_pp + 0.03, i, f"+{r.diff_pp:.2f} pp", va='center', fontsize=9)
ax.axvline(0, color=PS.REF, lw=0.8); ax.set_yticks(range(len(conv))); ax.set_yticklabels(conv.index); ax.invert_yaxis()
ax.set_xlabel('difference in purchase rate (percentage points), 95% Newcombe CI'); ax.set_title('Primary metric: conversion')
plt.tight_layout(); plt.savefig('../outputs/conversion_effects.png'); plt.show()
""")

nb.md("### Bayesian cross-check\nUniform Beta(1,1) priors. 'Expected loss' is the conversion rate we would expect to give up by choosing the first option if it is actually worse; it is the quantity many experimentation platforms use to decide when to ship.")
nb.code("""
bay = pd.DataFrame({f'{a} vs {b}': B.beta_binomial(g(a, 'conversion').sum(), (df.arm == a).sum(), g(b, 'conversion').sum(), (df.arm == b).sum(), seed=7)
                    for a, b in PAIRS}).T
display(bay[['prob_1_better', 'diff_ci_low', 'diff_ci_high', 'lift_median', 'lift_ci_low', 'lift_ci_high', 'expected_loss_ship_1']])
""")

nb.md("""
## 1.4 More precision from pre-experiment data (regression adjustment)
Customers' past-year spend (`history`), recency and purchase history were recorded before the email. Adjusting for them cannot bias a randomised comparison but can shrink the standard error. Two versions:
- **CUPED** with one covariate (`history`, past-year spend) for the spend metric.
- **Lin (2013)** regression with all pre-period covariates and treatment interactions, robust (HC2) standard errors.
""")
nb.code("""
Xm = X.to_numpy()
rows = []
for metric in ['conversion', 'visit', 'spend']:
    for a in ['mens', 'womens']:
        m = df.arm.isin([a, 'control']).to_numpy()
        y, t = df.loc[m, metric].to_numpy(float), (df.loc[m, 'arm'] == a).to_numpy(int)
        raw = S.welch(y[t == 1], y[t == 0]); lin = S.lin_adjusted(y, t, Xm[m])
        row = {'metric': metric, 'comparison': f'{a} vs control', 'raw_diff': raw['diff'], 'raw_se': raw['se'],
               'lin_diff': lin['diff'], 'lin_se': lin['se'], 'lin_ci_low': lin['ci_low'], 'lin_ci_high': lin['ci_high'],
               'lin_variance_reduction_pct': 100 * lin['variance_reduction']}
        if metric == 'spend':
            c = S.cuped(y, t, df.loc[m, 'history'].to_numpy(float)); row['cuped_variance_reduction_pct'] = 100 * c['variance_reduction']
        rows.append(row)
adj = pd.DataFrame(rows)
display(adj)
print('equivalent sample-size saving from regression adjustment = variance reduction (same precision with that much less data)')
""")

nb.md("""
**Reading this honestly:** regression adjustment barely helps here. It cuts variance by about 3% for visits and essentially 0% for conversion and spend, and CUPED with past-year spend gives a similarly negligible reduction. Variance reduction equals roughly the squared correlation between the covariate and the outcome, and a customer's past-year spend says very little about whether they buy in one particular two-week window. CUPED pays off when there is a pre-period version of the *same* metric measured over a comparable window (e.g. last month's sessions for a sessions metric); this dataset does not have one. Notebook 3 quantifies how strong that correlation must be for CUPED to matter.
""")

nb.md("## 1.5 Spend per customer\n99% of customers spend $0 and a few spend hundreds, so the Welch t-test (relying on the central limit theorem with ~21,000 per group) is cross-checked with a bootstrap and a permutation test.")
nb.code("""
rows = []
for a, b in PAIRS:
    w = S.welch(g(a, 'spend'), g(b, 'spend')); bt = S.bootstrap_diff(g(a, 'spend'), g(b, 'spend'), B=4000, seed=3)
    rows.append({'comparison': f'{a} vs {b}', 'diff_$': w['diff'], 'welch_low': w['ci_low'], 'welch_high': w['ci_high'], 'welch_p': w['p_value'],
                 'boot_low': bt['ci_low'], 'boot_high': bt['ci_high'], 'perm_p': S.permutation_test(g(a, 'spend'), g(b, 'spend'), B=4000, seed=4)})
spend = pd.DataFrame(rows).set_index('comparison'); spend['p_holm'] = S.holm(spend['welch_p'])
print(f"share spending $0: {100 * (df.spend == 0).mean():.1f}%")
display(spend)
""")

nb.md("""
### Where does the extra spend come from?
Extra revenue can come from more buyers or from bigger orders. Comparing average order size **among buyers** is descriptive only: the email changes *who* buys, so buyers are no longer a randomised comparison. The ratio metric **spend per visit** keeps the customer as the unit of analysis and uses the delta method for its variance.
""")
nb.code("""
buyers = df[df.conversion == 1].groupby('arm')['spend'].agg(['count', 'mean', 'median']).reindex(['control', 'mens', 'womens'])
display(buyers.rename(columns={'count': 'buyers', 'mean': 'avg_order_$', 'median': 'median_order_$'}))
rows = []
for a in ['mens', 'womens']:
    r1 = S.ratio_delta(g(a, 'spend'), g(a, 'visit'), g('control', 'spend'), g('control', 'visit'))
    r2 = S.ratio_delta(g(a, 'conversion'), g(a, 'visit'), g('control', 'conversion'), g('control', 'visit'))
    rows.append({'comparison': f'{a} vs control', 'spend_per_visit_1': r1['ratio_1'], 'spend_per_visit_0': r1['ratio_0'],
                 'diff_$': r1['diff'], 'ci_low': r1['ci_low'], 'ci_high': r1['ci_high'], 'p': r1['p_value'],
                 'conv_per_visit_1': r2['ratio_1'], 'conv_per_visit_0': r2['ratio_0'], 'conv_per_visit_p': r2['p_value']})
ratio = pd.DataFrame(rows).set_index('comparison'); display(ratio.T)
""")

nb.md("""
**Interpretation.** The emails mainly work by bringing more people to the site. Spend *per visit* is not significantly different from control for either email (its CIs include zero), and average order size among buyers is similar across groups. Visitors who arrived after the men's email did convert at a higher rate than control visitors; for the women's email that difference is not significant.
""")

nb.md("## 1.6 Results table (saved for the README and the recommendation)")
nb.code("""
res = pd.DataFrame({
    'metric': ['conversion'] * 3 + ['spend per customer'] * 3,
    'comparison': list(conv.index) + list(spend.index),
    'effect': [f'{v:+.2f} pp' for v in conv.diff_pp] + [f'{v:+.2f} $' for v in spend['diff_$']],
    'ci_95': [f'{l:+.2f} to {h:+.2f} pp' for l, h in zip(conv.newcombe_low_pp, conv.newcombe_high_pp)] +
             [f'{l:+.2f} to {h:+.2f} $' for l, h in zip(spend.welch_low, spend.welch_high)],
    'relative_lift': [f'{v:+.0f}%' for v in conv.rel_lift_pct] + [f'{100 * d / df.loc[df.arm == c.split(" vs ")[1], "spend"].mean():+.0f}%' for d, c in zip(spend['diff_$'], spend.index)],
    'p_holm': list(conv.p_holm) + list(spend.p_holm)})
display(res)
res.to_csv('../outputs/primary_results.csv', index=False)
conv.to_csv('../outputs/conversion_detail.csv'); spend.to_csv('../outputs/spend_detail.csv'); adj.to_csv('../outputs/regression_adjustment.csv', index=False)
bay.to_csv('../outputs/bayesian.csv'); ratio.to_csv('../outputs/ratio_metrics.csv')
pd.Series({'srm_p': srm['p_value'], 'max_abs_smd': bal.abs().max().max(), 'pct_zero_spend': 100 * (df.spend == 0).mean()}).to_csv('../outputs/validity.csv')
""")
nb.run_and_save(os.path.join(ROOT, "notebooks", "01_validity_and_primary_analysis.ipynb"))
