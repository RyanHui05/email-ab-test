# Email campaign A/B test: effects, targeting and test design

A full analysis of a real three-arm randomised experiment (64,000 retail customers): whether the emails worked, for whom, whether targeting pays, and how to design and monitor the next test. Every statistical method lives in a small Python package (`abkit/`) that is unit-tested against simulations with known answers.

**One-page decision memo for a non-technical reader: [RECOMMENDATION.md](RECOMMENDATION.md)**

## Data
- **Hillstrom MineThatData E-Mail Analytics Challenge (2008).** 64,000 customers who purchased in the previous 12 months, randomly assigned to a men's email, a women's email, or no email; visits, purchases and spend tracked for two weeks.
- Source: Kevin Hillstrom, MineThatData (https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html). Released publicly for analysis; no formal licence is attached, so the CSV is **not** redistributed here. `src/get_data.py` downloads it from the source.

## What is in it
| Notebook | Question | Methods |
|---|---|---|
| [01 Validity and primary analysis](notebooks/01_validity_and_primary_analysis.ipynb) | Was the experiment sound? Did the emails work? | Sample-ratio test, standardised mean differences, Newcombe vs Wald CIs, Holm correction, bootstrap and permutation tests, Bayesian beta-binomial with expected loss, regression adjustment (CUPED and Lin 2013 with HC2 SEs), delta-method ratio metrics |
| [02 Heterogeneity and targeting](notebooks/02_heterogeneity_and_targeting.ipynb) | Who responds? Should we target? | Pre-registered interaction tests, cross-fitted T/X/S-learner uplift models (gradient boosting), Qini curves with bootstrap CIs, decile calibration, inverse-propensity evaluation of targeting policies across assumed email costs |
| [03 Power and sequential testing](notebooks/03_power_and_sequential_testing.ipynb) | How should the next test be designed and monitored? | Analytic and simulation power, minimum detectable effect, CUPED sample-size savings, peeking simulation, mixture SPRT (always-valid p-values), replay of this experiment |

`abkit/` modules: `stats`, `bayes`, `power`, `sequential`, `uplift`, `hillstrom`. `tests/test_abkit.py`: 16 simulation tests. Examples: Newcombe CI coverage at a 1% base rate, z-test false-positive rate, CUPED unbiasedness and variance reduction against theory, delta method vs bootstrap, mSPRT false-positive control under 20 looks, and uplift learners recovering a planted effect.

## Key results (all produced by the notebooks)
- **Valid randomisation:** sample-ratio test p = 0.90; largest |standardised mean difference| across 16 covariates = 0.016.
- **Purchases:** control 0.57%, men's email 1.25%, women's email 0.88%.
  - Men's vs control: +0.68 points (95% CI 0.50 to 0.86), relative lift +119% (CI +77% to +173%).
  - Women's vs control: +0.31 points (CI 0.15 to 0.47).
  - Men's vs women's: +0.37 points (CI 0.17 to 0.57). All three are significant after Holm correction.
- **Spend per customer:** +$0.77 for men's vs control (CI $0.49 to $1.05) and +$0.42 for women's (CI $0.17 to $0.68). Spend per visit did not differ significantly: the emails work by bringing more people to the site.
- **Regression adjustment / CUPED reduced variance by about 0% to 3%.** The pre-period covariates barely predict two-week outcomes (correlation of past-year with two-week spend: 0.02), so this is reported as a limitation rather than a win.
- **Heterogeneity:** the women's email raised visits 6.2 points more among past women's-merchandise buyers (Holm p < 0.001). Uplift models ranked visit responders better than random for the women's email, but found no reliable heterogeneity in purchases.
- **Targeting:** an ML policy (choose the arm with the highest predicted net spend) did **not** beat "send everyone the men's email" at any assumed email cost from $0 to $1; it was significantly worse at $0.25 and $0.50.
- **Test design:** minimum detectable purchase lift at this size = 0.22 points (39% relative). Naive peeking with 5 to 50 looks raised false positives from 5% to 15% to 30%. The mSPRT held them at or below 1.5%. Replayed in random order, it would have stopped the men's test after a median of 3,684 customers per group (17% of the sample).

## Reproduce
```
pip install numpy pandas scipy statsmodels scikit-learn matplotlib nbformat nbclient ipykernel pytest
python src/get_data.py
python -m pytest -q tests
python src/build_01_primary.py
python src/build_02_uplift.py
python src/build_03_power.py
```
The build scripts generate and execute each notebook from top to bottom, so every number shown comes from a fresh run. HTML copies of the notebooks are in `notebooks/` for reading without Jupyter.

## Limitations
- One two-week test from 2008 on existing customers: no data on unsubscribes, long-term value or new customers.
- No cost data: profitability is shown as a function of an assumed cost per email.
- There is no customer ID; 6,562 rows are identical to another row on every column and are treated as separate customers.
- Subgroup findings that were not pre-registered (and the visit-based targeting idea) need a fresh test to confirm.
- The sequential replay uses random arrival orders because the data has no timestamps.
