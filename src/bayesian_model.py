"""
bayesian_model.py
------------------
Core Bayesian A/B testing logic.

Instead of a frequentist p-value (fixed sample size, binary pass/fail), we model
each variant's true conversion rate as a Beta distribution and update it as data
arrives. At any point we can ask a much more useful question than a p-value gives us:

    "What is the probability that B is actually better than A, right now?"

We estimate that probability with Monte Carlo sampling: draw many samples from each
variant's Beta posterior and see how often B's sample beats A's.
"""

import numpy as np
from scipy.stats import beta


def posterior_params(n_visitors: int, n_conversions: int, prior_alpha=1, prior_beta=1):
    """
    Beta(1,1) is a flat/uninformative prior (equivalent to 'we know nothing yet').
    Posterior after observing data is simply:
        alpha_post = prior_alpha + conversions
        beta_post  = prior_beta  + non-conversions
    This is the closed-form Bayesian update for a Beta-Binomial model.
    """
    alpha_post = prior_alpha + n_conversions
    beta_post = prior_beta + (n_visitors - n_conversions)
    return alpha_post, beta_post


def prob_b_beats_a(
    n_visitors_a: int,
    n_conversions_a: int,
    n_visitors_b: int,
    n_conversions_b: int,
    n_samples: int = 20000,
    rng: np.random.Generator = None,
) -> float:
    """
    Monte Carlo estimate of P(true_rate_B > true_rate_A | data seen so far).
    """
    if rng is None:
        rng = np.random.default_rng()

    a_alpha, a_beta = posterior_params(n_visitors_a, n_conversions_a)
    b_alpha, b_beta = posterior_params(n_visitors_b, n_conversions_b)

    samples_a = rng.beta(a_alpha, a_beta, size=n_samples)
    samples_b = rng.beta(b_alpha, b_beta, size=n_samples)

    return float(np.mean(samples_b > samples_a))


def credible_interval(n_visitors: int, n_conversions: int, ci: float = 0.95):
    """
    95% credible interval for the true conversion rate of a single variant.
    (This is the Bayesian analog of a confidence interval — but with the more
    intuitive interpretation: "there's a 95% probability the true rate is in
    this range," which a frequentist CI technically does NOT let you say.)
    """
    alpha_post, beta_post = posterior_params(n_visitors, n_conversions)
    lower = beta.ppf((1 - ci) / 2, alpha_post, beta_post)
    upper = beta.ppf(1 - (1 - ci) / 2, alpha_post, beta_post)
    return lower, upper


if __name__ == "__main__":
    # Quick sanity check: B clearly better than A
    p = prob_b_beats_a(
        n_visitors_a=1000, n_conversions_a=100,
        n_visitors_b=1000, n_conversions_b=130,
    )
    print(f"P(B beats A) = {p:.3f}  (expect this to be high, B converts better)")

    lo, hi = credible_interval(n_visitors=1000, n_conversions=130)
    print(f"95% credible interval for B's true rate: [{lo:.3f}, {hi:.3f}]")
