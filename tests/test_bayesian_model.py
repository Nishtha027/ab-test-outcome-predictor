import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
from bayesian_model import posterior_params, prob_b_beats_a, credible_interval


def test_posterior_params_flat_prior():
    alpha, beta = posterior_params(n_visitors=100, n_conversions=20)
    assert alpha == 21  # 1 (prior) + 20 conversions
    assert beta == 81   # 1 (prior) + 80 non-conversions


def test_prob_b_beats_a_when_b_is_clearly_better():
    rng = np.random.default_rng(0)
    p = prob_b_beats_a(
        n_visitors_a=5000, n_conversions_a=500,   # 10% rate
        n_visitors_b=5000, n_conversions_b=750,   # 15% rate
        rng=rng,
    )
    assert p > 0.95, f"Expected high confidence B wins, got {p}"


def test_prob_b_beats_a_when_identical():
    rng = np.random.default_rng(0)
    p = prob_b_beats_a(
        n_visitors_a=5000, n_conversions_a=500,
        n_visitors_b=5000, n_conversions_b=500,
        rng=rng,
    )
    assert 0.35 < p < 0.65, f"Expected ~50% when identical, got {p}"


def test_credible_interval_bounds():
    lo, hi = credible_interval(n_visitors=1000, n_conversions=100)
    assert 0 <= lo < hi <= 1
    # observed rate should fall inside its own credible interval
    assert lo <= 0.10 <= hi


def test_more_data_narrows_credible_interval():
    lo_small, hi_small = credible_interval(n_visitors=100, n_conversions=10)
    lo_large, hi_large = credible_interval(n_visitors=10000, n_conversions=1000)
    assert (hi_large - lo_large) < (hi_small - lo_small)
