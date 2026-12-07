"""abkit: small, tested toolkit for analysing randomised experiments (A/B tests).

Modules
    stats       frequentist estimates: proportions, means, ratio metrics, regression adjustment (CUPED / Lin)
    bayes       beta-binomial posteriors for conversion rates
    power       sample size, minimum detectable effect, simulation power for skewed metrics
    sequential  peeking simulation and the mixture SPRT (always-valid p-values)
    uplift      heterogeneous effects: cross-fitted T/X-learners, Qini curves, policy evaluation
"""
from . import stats, bayes, power, sequential, uplift  # noqa: F401
