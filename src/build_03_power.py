"""Build + execute notebooks/03_power_and_sequential_testing.ipynb"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nbbuild import NB

nb = NB()
nb.md("""
# 3. Power, sample size and stopping early

Three planning questions for the *next* email test:
1. What effect sizes could this design detect, for purchases and for (very skewed) spend?
2. Would variance reduction (CUPED) let a future test use fewer customers?
3. Can we look at results while the test runs and stop early, without inflating false positives?
""")
nb.code("""
import sys, numpy as np, pandas as pd, matplotlib.pyplot as plt
sys.path.insert(0, '..')
from abkit import power as P, sequential as Q, hillstrom as H, stats as S
from IPython.display import display
pd.options.display.float_format = '{:,.4f}'.format
from abkit import plotstyle as PS
PS.apply()
BLUE, ORANGE, GREY, GREEN = PS.BLUE, PS.ORANGE, PS.GREY, PS.AQUA
df = H.load()
ctrl = df[df.arm == 'control']; n = int(df.arm.value_counts().min()); p0 = ctrl.conversion.mean()
print(f'control conversion {p0:.4%}, customers per group {n:,}')
""")

nb.md("## 3.1 Purchases: what could this design detect?")
nb.code("""
mde = P.mde_two_prop(p0, n)
print(f'minimum detectable lift at 80% power, alpha 0.05: {100 * mde:.2f} pp ({mde / p0:.0%} relative)')
for arm in ['mens', 'womens']:
    p1 = df.loc[df.arm == arm, 'conversion'].mean()
    print(f'power to detect the observed {arm} effect ({100 * (p1 - p0):.2f} pp): {P.power_two_prop(p0, p1, n):.3f}')
size = pd.DataFrame([{'relative lift': f'{r:.0%}', 'absolute lift (pp)': 100 * p0 * r, 'customers per group': P.n_two_prop(p0, p0 * (1 + r)),
                      'total for a 3-arm test': 3 * P.n_two_prop(p0, p0 * (1 + r))} for r in [0.10, 0.20, 0.30, 0.50, 1.00]])
display(size)
""")

nb.md("""
## 3.2 Spend: simulation power for a zero-heavy metric
Normal-theory formulas use only the standard deviation, but spend is 99% zeros with a long tail. Here power is simulated directly: control customers are resampled, and the treatment effect is modelled the way notebook 1 found it works, **as extra buyers**: each non-buyer converts with extra probability d, with an order value drawn from real buyers' orders. Each simulation runs a Welch test.
""")
nb.code("""
orders = df.loc[df.conversion == 1, 'spend'].to_numpy()
spend0 = ctrl.spend.to_numpy()
def extra_buyers(d):
    def f(x, rng):
        x = x.copy(); new = (x == 0) & (rng.random(len(x)) < d)
        x[new] = rng.choice(orders, new.sum()); return x
    return f
rows = []
for d in [0.002, 0.004, 0.0068]:
    delta = d * orders.mean()
    rows.append({'extra buyers per 100 customers': 100 * d, 'implied spend lift $': delta,
                 'simulated power (n=21,306)': P.simulated_power_means(spend0, extra_buyers(d), n, sims=500, seed=1),
                 'normal-formula n per group': P.n_means(spend0.std(ddof=1), delta)})
sp = pd.DataFrame(rows); display(sp)
""")

nb.md("""
## 3.3 Would CUPED help a future test?
CUPED shrinks variance by about rho^2, where rho is the correlation between the outcome and a pre-period covariate, so the required sample shrinks by the same factor. In this data the only pre-period spend measure is past-year spend (`history`).
""")
nb.code("""
rho_hist = np.corrcoef(df.spend, df.history)[0, 1]
print(f'correlation between two-week spend and past-year spend: {rho_hist:.3f}  ->  variance reduction {rho_hist ** 2:.2%}')
sd, delta = spend0.std(ddof=1), 0.42
cup = pd.DataFrame([{'pre-period correlation rho': r, 'variance reduction': r * r, 'customers per group for +$0.42': P.n_means(sd, delta, variance_reduction=r * r)}
                    for r in [rho_hist, 0.2, 0.3, 0.5, 0.7]])
display(cup)
""")

nb.md("""
## 3.4 The peeking problem
Teams often check a running test daily and stop as soon as p < 0.05. Each look is another chance for noise to cross the line. The simulation below uses this experiment's rates and size: under **no true effect**, how often does each monitoring rule declare a winner?
- **fixed**: one test at the planned end (the design the p-values assume)
- **naive peeking**: a z-test at every look, stop at the first p < 0.05
- **mSPRT**: mixture sequential probability ratio test (Johari et al., 2017), an *always-valid* rule that can be checked at every look
""")
nb.code("""
rows = []
for looks in [5, 10, 20, 50]:
    r = Q.simulate_peeking(p0, p0, n_max=n, n_looks=looks, sims=1500, seed=looks)
    rows.append({'looks': looks, 'false positives: fixed': r['fixed'], 'false positives: naive peeking': r['naive_peek'], 'false positives: mSPRT': r['msprt']})
fp = pd.DataFrame(rows).set_index('looks'); display(fp)
fig, ax = plt.subplots(figsize=(6.2, 3.4))
ax.plot(fp.index, 100 * fp['false positives: naive peeking'], 'o-', color=ORANGE, label='naive peeking')
ax.plot(fp.index, 100 * fp['false positives: mSPRT'], 'o-', color=BLUE, label='mSPRT')
ax.plot(fp.index, 100 * fp['false positives: fixed'], 'o-', color=GREY, label='single test at the end')
ax.axhline(5, color=PS.REF, ls='--', lw=0.8); ax.set_xscale('log'); ax.set_xticks(fp.index); ax.set_xticklabels(fp.index)
ax.set_xlabel('number of looks'); ax.set_ylabel('false-positive rate (%)'); ax.legend(); ax.set_title('No true effect: how often is a winner declared?')
plt.tight_layout(); plt.savefig('../outputs/peeking.png'); plt.show()
""")
nb.md("### The price of always-valid monitoring: power and average sample size\nWith a real effect of the size observed, how often does each rule detect it, and how many customers per group does it use on average?")
nb.code("""
rows = []
for arm in ['mens', 'womens']:
    p1 = df.loc[df.arm == arm, 'conversion'].mean()
    r = Q.simulate_peeking(p0, p1, n_max=n, n_looks=20, sims=1500, seed=7)
    rows.append({'true effect': f'{arm} ({100 * (p1 - p0):.2f} pp)', 'power: fixed': r['fixed'], 'power: mSPRT (20 looks)': r['msprt'],
                 'avg customers per group: mSPRT': r['avg_n_msprt'], 'share of full sample': r['avg_n_msprt'] / n})
pw = pd.DataFrame(rows); display(pw)
""")

nb.md("""
## 3.5 Replaying this experiment with sequential monitoring
The data has no arrival timestamps, so customers are put in a **random order** (repeated 300 times) and fed to the mSPRT pair by pair. This shows when the test *could* have stopped if it had been monitored continuously. It is a simulation of monitoring, not a claim about when real customers arrived.
""")
nb.code("""
rng = np.random.default_rng(11)
tau2 = (0.5 * p0) ** 2
stops = {}
for arm in ['mens', 'womens']:
    y1 = df.loc[df.arm == arm, 'conversion'].to_numpy(float); y0 = ctrl.conversion.to_numpy(float); m = min(len(y1), len(y0))
    s = []
    for _ in range(300):
        a, b = rng.permutation(y1)[:m], rng.permutation(y0)[:m]
        nn, diff, pav = Q.msprt_path(a, b, tau2)
        hit = np.argmax(pav < 0.05) if (pav < 0.05).any() else None
        s.append(nn[hit] if hit is not None else np.nan)
    stops[arm] = np.array(s)
    print(f"{arm}: stopped in {np.mean(~np.isnan(stops[arm])):.0%} of orderings; median stop at {np.nanmedian(stops[arm]):,.0f} customers per group "
          f"({np.nanmedian(stops[arm]) / m:.0%} of the {m:,} available)")
# one example path
a, b = rng.permutation(df.loc[df.arm == 'mens', 'conversion'].to_numpy(float))[:n], rng.permutation(ctrl.conversion.to_numpy(float))[:n]
nn, diff, pav = Q.msprt_path(a, b, tau2)
pooled = (np.cumsum(a) + np.cumsum(b)) / (2 * nn); se = np.sqrt(np.maximum(2 * pooled * (1 - pooled) / nn, 1e-12))
from scipy import stats as st
pnaive = 2 * st.norm.sf(np.abs(diff) / se)
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.plot(nn, pnaive, color=ORANGE, lw=1, label='naive p-value (recomputed every pair)')
ax.plot(nn, pav, color=BLUE, lw=2, label='always-valid p-value (mSPRT)')
ax.axhline(0.05, color=PS.REF, ls='--', lw=0.8); ax.set_yscale('log'); ax.set_ylim(1e-6, 1.2)
ax.set_xlabel('customers per group so far'); ax.set_ylabel('p-value'); ax.legend(fontsize=8); ax.set_title("Men's email vs control, one random ordering")
plt.tight_layout(); plt.savefig('../outputs/sequential_replay.png'); plt.show()
""")
nb.code("""
out = {'mde_pp': 100 * mde, 'mde_rel': mde / p0, 'rho_history_spend': rho_hist}
for looks, r in fp.iterrows():
    out[f'fp_naive_{looks}'] = r['false positives: naive peeking']; out[f'fp_msprt_{looks}'] = r['false positives: mSPRT']
for arm in stops:
    out[f'stop_rate_{arm}'] = float(np.mean(~np.isnan(stops[arm]))); out[f'median_stop_{arm}'] = float(np.nanmedian(stops[arm]))
pd.Series(out).to_csv('../outputs/power_sequential_summary.csv'); size.to_csv('../outputs/sample_size_table.csv', index=False)
sp.to_csv('../outputs/spend_power.csv', index=False); pw.to_csv('../outputs/sequential_power.csv', index=False)
""")
nb.md("""
## 3.6 Findings
- **Design sensitivity.** With ~21,300 customers per group and a 0.57% base rate, the test could detect a purchase lift of 0.22 points (a 39% relative lift) with 80% power. Detecting a 10% relative lift would need about 286,000 customers per group. Small purchase effects are expensive to measure at a 0.6% base rate.
- **Spend.** Simulated power agrees with the normal formula here: with 21,000+ per group the sample mean is close to normal even though individual spend is extremely skewed.
- **CUPED would not help with the available covariates** (correlation 0.02, variance reduction 0.05%). A pre-period measure correlated at about 0.5 with two-week spend would cut the sample by a quarter; that requires collecting spend in a comparable window before the test.
- **Peeking is costly.** Stopping at the first p < 0.05 raised the false-positive rate from 5% to 15% with 5 looks and to 30% with 50 looks.
- **Always-valid monitoring works.** The mSPRT kept false positives at or below 1.5% at every number of looks (conservative), still detected the men's-email effect every time, and on average stopped after 24% of the planned sample. The price is power for smaller effects: 81% vs 96% for the women's-email effect.
- **Replay.** Fed this experiment's real outcomes in random order, the mSPRT would have stopped the men's-email test after a median of about 3,700 customers per group (17% of the sample) and the women's after about 10,500 (49%).
""")
nb.run_and_save(os.path.join(ROOT, "notebooks", "03_power_and_sequential_testing.ipynb"))
