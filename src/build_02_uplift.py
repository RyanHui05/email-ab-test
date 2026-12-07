"""Build + execute notebooks/02_heterogeneity_and_targeting.ipynb"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nbbuild import NB

nb = NB()
nb.md("""
# 2. Who responds, and who should get which email?

Notebook 1 showed both emails raise purchases on average. A business question follows: **should every customer get an email, and which one?** That needs *heterogeneous* effects: how the effect varies across customers.

Approach, in order of how much to trust it:
1. **Pre-registered subgroup tests**: a few hypotheses stated up front, tested as treatment-by-covariate interactions with Holm correction.
2. **Uplift models**: machine-learning estimates of each customer's individual effect (T-, X- and S-learners), **cross-fitted** so every customer is scored by models that never saw them, and judged with Qini curves.
3. **Targeting policy**: pick the arm with the highest predicted net revenue per customer, and evaluate that policy *on the experiment itself* with inverse-propensity weighting (unbiased because assignment was random with known probability 1/3).
""")
nb.code("""
import sys, numpy as np, pandas as pd, matplotlib.pyplot as plt, warnings
sys.path.insert(0, '..')
warnings.filterwarnings('ignore')
from abkit import stats as S, uplift as U, hillstrom as H
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
import statsmodels.formula.api as smf
from IPython.display import display
pd.options.display.float_format = '{:,.4f}'.format
from abkit import plotstyle as PS
PS.apply()
BLUE, ORANGE, GREY, GREEN = PS.BLUE, PS.ORANGE, PS.GREY, PS.AQUA
df = H.load(); X = H.covariates(df); Xm = X.to_numpy(float)
""")

nb.md("""
## 2.1 Pre-registered subgroup hypotheses
| # | Hypothesis | Test |
|---|---|---|
| H1 | The men's email works better for customers who bought **men's** merchandise last year | `mens` x treatment interaction (men's email vs control) |
| H2 | The women's email works better for customers who bought **women's** merchandise last year | `womens` x treatment interaction (women's email vs control) |
| H3 | Effects differ for **new** customers (first purchase in the last 12 months) | `newbie` x treatment, both emails |
| H4 | Effects grow with past-year spend | `log(history)` x treatment, both emails |

Linear probability models with robust (HC2) standard errors; outcomes: visit (more frequent, so more power) and conversion. Holm correction across all interaction tests in the table.
""")
nb.code("""
tests = [('H1', 'mens', 'mens'), ('H2', 'womens', 'womens'), ('H3', 'mens', 'newbie'), ('H3', 'womens', 'newbie'),
         ('H4', 'mens', 'log_history'), ('H4', 'womens', 'log_history')]
d = df.assign(log_history=np.log1p(df.history))
rows = []
for outcome in ['visit', 'conversion']:
    for h, arm, mod in tests:
        sub = d[d.arm.isin([arm, 'control'])].assign(t=lambda s: (s.arm == arm).astype(int))
        fit = smf.ols(f'{outcome} ~ t * {mod}', data=sub).fit(cov_type='HC2')
        term = f't:{mod}'
        rows.append({'hypothesis': h, 'outcome': outcome, 'email': arm, 'moderator': mod,
                     'interaction_pp': 100 * fit.params[term], 'ci_low_pp': 100 * fit.conf_int().loc[term, 0],
                     'ci_high_pp': 100 * fit.conf_int().loc[term, 1], 'p_value': fit.pvalues[term]})
hte = pd.DataFrame(rows); hte['p_holm'] = S.holm(hte['p_value'])
display(hte)
""")
nb.code("""
# Effects inside each subgroup, for a picture of the interactions
rows = []
for arm in ['mens', 'womens']:
    for mod in ['mens', 'womens', 'newbie']:
        for lvl in [0, 1]:
            s = df[df[mod] == lvl]
            for outcome in ['visit', 'conversion']:
                r = S.prop_diff(s.loc[s.arm == arm, outcome].sum(), (s.arm == arm).sum(), s.loc[s.arm == 'control', outcome].sum(), (s.arm == 'control').sum())
                rows.append({'email': arm, 'subgroup': f'{mod}={lvl}', 'outcome': outcome, 'n': len(s), 'effect_pp': 100 * r['diff'],
                             'low': 100 * r['ci_low'], 'high': 100 * r['ci_high']})
sg = pd.DataFrame(rows)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, outcome in zip(axes, ['visit', 'conversion']):
    s = sg[sg.outcome == outcome].reset_index(drop=True)
    for i, r in s.iterrows():
        ax.errorbar(r.effect_pp, i, xerr=[[r.effect_pp - r.low], [r.high - r.effect_pp]], fmt='o', color=BLUE if r.email == 'mens' else ORANGE, capsize=3)
    ax.set_yticks(range(len(s))); ax.set_yticklabels([f"{e}: {g}" for e, g in zip(s.email, s.subgroup)], fontsize=8)
    ax.axvline(0, color=PS.REF, lw=0.8); ax.set_title(f'{outcome}: effect vs control (pp)')
axes[0].invert_yaxis(); plt.tight_layout(); plt.savefig('../outputs/subgroup_effects.png'); plt.show()
""")

nb.md("""
## 2.2 Uplift models
For each email vs control, estimate a customer-level effect tau(x) = P(outcome | x, email) - P(outcome | x, no email) with three standard meta-learners using gradient-boosted trees, all cross-fitted with 5 folds:
- **T-learner**: separate models for treated and control.
- **X-learner** (Kunzel et al., 2019): imputes individual effects and regresses them on x; often better when effects are small.
- **S-learner**: one model with treatment as a feature.

**Qini coefficient**: area between the model's Qini curve and random targeting; above 0 means the model ranks responders better than chance. Its 95% CI comes from bootstrapping customers (predictions held fixed).
""")
nb.code("""
clf = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=200, l2_regularization=1.0, random_state=0)
reg = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=200, l2_regularization=1.0, random_state=0)

def boot_qini(y, t, s, B=300, seed=0):
    rng = np.random.default_rng(seed); vals = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y)); vals.append(U.qini_coefficient(y[i], t[i], s[i]))
    return np.percentile(vals, [2.5, 97.5])

scores, rows = {}, []
for arm in ['mens', 'womens']:
    m = df.arm.isin([arm, 'control']).to_numpy()
    t = (df.arm[m] == arm).to_numpy(int)
    for outcome in ['visit', 'conversion']:
        y = df.loc[m, outcome].to_numpy(int)
        for learner in ['T', 'X', 'S']:
            s = U.cross_fit_uplift(Xm[m], y, t, learner=learner, clf=clf, reg=reg, seed=0)
            scores[(arm, outcome, learner)] = s
            lo, hi = boot_qini(y, t, s)
            rows.append({'email': arm, 'outcome': outcome, 'learner': learner, 'qini': U.qini_coefficient(y, t, s), 'qini_ci_low': lo, 'qini_ci_high': hi})
qtab = pd.DataFrame(rows)
display(qtab)
""")
nb.code("""
fig, axes = plt.subplots(2, 2, figsize=(10, 7))
for (i, arm), (j, outcome) in [((i, a), (j, o)) for i, a in enumerate(['mens', 'womens']) for j, o in enumerate(['visit', 'conversion'])]:
    ax = axes[i, j]; m = df.arm.isin([arm, 'control']).to_numpy(); t = (df.arm[m] == arm).to_numpy(int); y = df.loc[m, outcome].to_numpy(int)
    for learner, col in [('T', BLUE), ('X', ORANGE), ('S', GREEN)]:
        f, q = U.qini_curve(y, t, scores[(arm, outcome, learner)])
        ax.plot(f, 100 * q, color=col, label=f'{learner}-learner')
    ax.plot([0, 1], [0, 100 * q[-1]], color=GREY, ls='--', label='random targeting')
    ax.set_title(f"{arm} email - {outcome}"); ax.set_xlabel('share of customers emailed (ranked by model)'); ax.set_ylabel('incremental responders (% of customers)')
    ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig('../outputs/qini_curves.png'); plt.show()
""")
nb.md("### Does a high predicted uplift mean a high observed uplift?\nCustomers are split into deciles by predicted uplift (best learner per email on visits); the observed effect inside each decile is computed from the raw randomised data.")
nb.code("""
dec = {}
for arm in ['mens', 'womens']:
    best = qtab[(qtab.email == arm) & (qtab.outcome == 'visit')].sort_values('qini', ascending=False).iloc[0].learner
    m = df.arm.isin([arm, 'control']).to_numpy(); t = (df.arm[m] == arm).to_numpy(int); y = df.loc[m, 'visit'].to_numpy(int)
    dec[arm] = U.uplift_by_group(y, t, scores[(arm, 'visit', best)], n_groups=10)
    print(f"{arm} email, {best}-learner, visits: observed uplift by predicted-uplift decile (1 = highest predicted)")
    display(dec[arm][['customers', 'mean_predicted_uplift', 'treated_rate', 'control_rate', 'observed_uplift']])
fig, ax = plt.subplots(figsize=(6.5, 3.4))
for arm, col in [('mens', BLUE), ('womens', ORANGE)]:
    ax.plot(dec[arm].index.astype(int), 100 * dec[arm].observed_uplift, 'o-', color=col, label=f"{arm} email")
ax.axhline(0, color=PS.REF, lw=0.8); ax.set_xlabel('decile of predicted uplift (1 = highest)'); ax.set_ylabel('observed visit uplift (pp)')
ax.legend(); ax.set_title('Observed effect by predicted-uplift decile'); plt.tight_layout(); plt.savefig('../outputs/uplift_deciles.png'); plt.show()
""")

nb.md("""
## 2.3 A targeting policy, evaluated on the experiment
**Policy.** For each customer, predict expected spend under each arm and choose the arm with the highest expected spend minus the cost of sending an email.
Expected spend under arm a = P(purchase | x, a) x average order value in arm a. The purchase models are cross-fitted (5 folds, all three arms), so no customer's decision uses a model trained on them.

**Evaluation.** Because assignment was random with probability 1/3 per arm, the average outcome a policy *would* achieve is estimated without bias by inverse-propensity weighting: average of 1{assigned arm = policy's arm} x outcome / (1/3). CIs: bootstrap; comparisons against "email everyone the men's version" use paired bootstrap draws.

**Email cost.** Not in the data. It is scanned over a range of assumed values (cost of sending plus any discount or annoyance cost per email), so the result shows how the conclusion depends on it.
""")
nb.code("""
arms = np.array(['control', 'mens', 'womens'])
a_obs = df['arm'].to_numpy(); y_conv = df['conversion'].to_numpy(int); spend = df['spend'].to_numpy(float)
prop = {'control': 1 / 3, 'mens': 1 / 3, 'womens': 1 / 3}
P = np.zeros((len(df), 3)); AOV = np.zeros((len(df), 3))
for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(Xm, y_conv * 3 + pd.Categorical(a_obs, categories=arms).codes):
    for k, a in enumerate(arms):
        idx = tr[a_obs[tr] == a]
        P[te, k] = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=200, l2_regularization=1.0, random_state=0).fit(Xm[idx], y_conv[idx]).predict_proba(Xm[te])[:, 1]
        AOV[te, k] = spend[idx][y_conv[idx] == 1].mean()
EXP = P * AOV                                   # expected spend per customer under each arm
print('mean predicted purchase probability by arm:', dict(zip(arms, P.mean(0).round(4))))
print('mean average order value used (training folds):', dict(zip(arms, AOV.mean(0).round(2))))
""")
nb.code("""
def evaluate(cost, B=1000, seed=0):
    net_obs = spend - cost * (a_obs != 'control')                       # realised net revenue under the arm actually received
    pol_model = arms[np.argmax(EXP - cost * np.array([0, 1, 1]), axis=1)]
    pols = {'no email': np.full(len(df), 'control'), "everyone: men's": np.full(len(df), 'mens'),
            "everyone: women's": np.full(len(df), 'womens'), 'model policy': pol_model}
    p = np.array([prop[a] for a in a_obs])
    contrib = {k: (a_obs == v) * net_obs / p for k, v in pols.items()}
    rng = np.random.default_rng(seed); idx = [rng.integers(0, len(df), len(df)) for _ in range(B)]
    out = []
    for k, c in contrib.items():
        bs = np.array([c[i].mean() for i in idx]); diff = np.array([(c[i] - contrib["everyone: men's"][i]).mean() for i in idx])
        out.append({'cost_per_email': cost, 'policy': k, 'net_revenue_per_customer': c.mean(), 'ci_low': np.percentile(bs, 2.5), 'ci_high': np.percentile(bs, 97.5),
                    'vs_all_mens': c.mean() - contrib["everyone: men's"].mean(), 'vs_all_mens_low': np.percentile(diff, 2.5), 'vs_all_mens_high': np.percentile(diff, 97.5),
                    'share_emailed': float((pols[k] != 'control').mean()), 'share_mens': float((pols[k] == 'mens').mean())})
    return out
pol = pd.DataFrame([r for c in [0.0, 0.10, 0.25, 0.50, 1.00] for r in evaluate(c)])
display(pol)
pol.to_csv('../outputs/policy_evaluation.csv', index=False)
""")
nb.code("""
fig, ax = plt.subplots(figsize=(7, 3.8))
cols = {'no email': GREY, "everyone: men's": BLUE, "everyone: women's": ORANGE, 'model policy': GREEN}
for k, g in pol.groupby('policy'):
    ax.errorbar(g.cost_per_email + {'no email': -0.012, "everyone: men's": -0.004, "everyone: women's": 0.004, 'model policy': 0.012}[k], g.net_revenue_per_customer,
                yerr=[g.net_revenue_per_customer - g.ci_low, g.ci_high - g.net_revenue_per_customer], fmt='o-', color=cols[k], capsize=3, label=k)
ax.set_xlabel('assumed cost per email ($)'); ax.set_ylabel('net revenue per customer ($), 95% CI'); ax.legend(fontsize=8)
ax.set_title('Policy value estimated from the randomised experiment'); plt.tight_layout(); plt.savefig('../outputs/policy_value.png'); plt.show()
""")
nb.md("### Break-even: at what email cost does sending stop paying?")
nb.code("""
eff = pd.read_csv('../outputs/spend_detail.csv', index_col=0)
for a in ['mens vs control', 'womens vs control']:
    r = eff.loc[a]
    print(f"{a}: extra spend per email ${r['diff_$']:.2f} (95% CI {r.welch_low:.2f} to {r.welch_high:.2f}). "
          f"Emailing everyone pays off on revenue alone while the all-in cost per email is below this; but spend is revenue, not profit: "
          f"at a gross margin m, the break-even cost is m x ${r['diff_$']:.2f} (e.g. ${0.4 * r['diff_$']:.2f} at a 40% margin).")
""")
nb.code("""
qtab.to_csv('../outputs/qini_results.csv', index=False); hte.to_csv('../outputs/interaction_tests.csv', index=False)
for arm in dec: dec[arm].to_csv(f'../outputs/uplift_deciles_{arm}.csv')
""")
nb.md("""
## 2.4 Findings
- **H2 holds for visits.** The women's email raises visits by about 6 percentage points *more* among customers who bought women's merchandise last year (Holm-adjusted p < 0.001). For purchases the same interaction is positive but only borderline after correction. H1 (the mirror hypothesis for the men's email) is not supported. The men's email works about equally well across these groups.
- **Uplift models find real but small heterogeneity, and only for visits.** For the women's email all three learners rank customers better than random on visits (Qini CIs exclude zero); the bottom deciles get almost no lift. For purchases, the Qini coefficients are near zero: with ~0.6-1.3% conversion there is too little signal to learn individual purchase effects from 42,000 customers.
- **Model-based targeting did not beat the simple rule.** Judged on the experiment itself, "send everyone the men's email" earned at least as much as the model policy at every assumed email cost up to $0.50, and significantly more at $0.25 and $0.50. At an assumed $1.00 per email, sending no email at all scores highest, though not significantly above the men's-email-for-everyone policy.
- **Practical recommendation:** send the men's email to everyone; do not deploy a purchase-uplift model on this data. The women's-email-for-women's-buyers effect on visits is a candidate for a *new* targeted test (it cannot be validated on the data that suggested it).
""")
nb.run_and_save(os.path.join(ROOT, "notebooks", "02_heterogeneity_and_targeting.ipynb"))
