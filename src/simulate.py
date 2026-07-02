"""
simulate.py
-----------
Generates synthetic A/B test experiments with a KNOWN ground-truth winner,
so we can later measure how accurately (and how quickly) our Bayesian model
and classifier predict that winner.

Each simulated experiment:
  - has a "true" conversion rate for variant A and variant B (unknown to the model)
  - simulates visitors arriving one at a time (Bernoulli trials)
  - records cumulative conversions at several checkpoints (10%, 25%, 50%, 75%, 100%
    of total traffic) so we can evaluate "how early could we have known the winner?"
"""

import os
import numpy as np
import pandas as pd

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def simulate_single_experiment(
    true_rate_a: float,
    true_rate_b: float,
    n_visitors_per_arm: int,
    checkpoints: tuple = (0.10, 0.25, 0.50, 0.75, 1.00),
    rng: np.random.Generator = None,
) -> pd.DataFrame:
    """
    Simulate one A/B test and return a dataframe of cumulative stats at each checkpoint.
    """
    if rng is None:
        rng = np.random.default_rng()

    # Simulate each visitor as a Bernoulli trial: 1 = converted, 0 = did not
    trials_a = rng.binomial(1, true_rate_a, size=n_visitors_per_arm)
    trials_b = rng.binomial(1, true_rate_b, size=n_visitors_per_arm)

    cum_conversions_a = np.cumsum(trials_a)
    cum_conversions_b = np.cumsum(trials_b)

    rows = []
    for pct in checkpoints:
        idx = max(1, int(n_visitors_per_arm * pct) - 1)  # index into cumulative array
        n_seen = idx + 1
        rows.append(
            {
                "checkpoint_pct": pct,
                "n_visitors_a": n_seen,
                "n_conversions_a": int(cum_conversions_a[idx]),
                "n_visitors_b": n_seen,
                "n_conversions_b": int(cum_conversions_b[idx]),
            }
        )

    return pd.DataFrame(rows)


def simulate_many_experiments(
    n_experiments: int = 500,
    n_visitors_per_arm: int = 5000,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Simulate a whole batch of experiments with randomly varying true effect sizes,
    including many "no real difference" experiments (this matters — most real A/B
    tests DON'T find a winner, and a good model needs to learn that too).

    Returns a long-format dataframe: one row per (experiment, checkpoint).
    """
    rng = np.random.default_rng(seed)
    all_rows = []

    for exp_id in range(n_experiments):
        # Baseline conversion rate, typical for web/app conversion events
        base_rate = rng.uniform(0.03, 0.25)

        # 40% of experiments: no real difference (this is realistic — most A/B
        # tests are null results). 60%: a real effect of varying size.
        if rng.random() < 0.40:
            lift = 0.0
        else:
            lift = rng.uniform(-0.30, 0.30)  # relative lift, can hurt or help

        true_rate_a = base_rate
        true_rate_b = np.clip(base_rate * (1 + lift), 0.001, 0.999)

        true_winner = "B" if true_rate_b > true_rate_a else (
            "A" if true_rate_a > true_rate_b else "tie"
        )

        exp_df = simulate_single_experiment(
            true_rate_a, true_rate_b, n_visitors_per_arm, rng=rng
        )
        exp_df["experiment_id"] = exp_id
        exp_df["true_rate_a"] = true_rate_a
        exp_df["true_rate_b"] = true_rate_b
        exp_df["true_winner"] = true_winner
        all_rows.append(exp_df)

    return pd.concat(all_rows, ignore_index=True)


if __name__ == "__main__":
    df = simulate_many_experiments(n_experiments=500, n_visitors_per_arm=5000)
    out_path = os.path.join(BASE_DIR, "data", "simulated_experiments.csv")
    df.to_csv(out_path, index=False)
    print(f"Simulated {df['experiment_id'].nunique()} experiments -> {out_path}")
    print(df.head(10))
