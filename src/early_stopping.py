"""
early_stopping.py
------------------
This is where we answer the project's core question: "how much faster can we
decide a winner using Bayesian early stopping, compared to waiting for the full
sample?" and "how often is the early call actually correct?"

Rule: at each checkpoint, if P(B beats A) > UPPER_THRESHOLD or < LOWER_THRESHOLD,
we declare a winner early and stop. Otherwise we keep collecting data.
"""

import os
import numpy as np
import pandas as pd

from bayesian_model import prob_b_beats_a

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

UPPER_THRESHOLD = 0.95
LOWER_THRESHOLD = 0.05


def evaluate_experiment(exp_df: pd.DataFrame, rng: np.random.Generator) -> dict:
    """
    Walk through checkpoints in order for a single experiment; stop as soon as
    the Bayesian probability crosses a confidence threshold.
    """
    exp_df = exp_df.sort_values("checkpoint_pct")
    true_winner = exp_df["true_winner"].iloc[0]

    decided = False
    decision_checkpoint = 1.0  # default: never crossed threshold, decide at 100%
    predicted_winner = None
    prob_at_decision = None

    for _, row in exp_df.iterrows():
        p_b_beats_a = prob_b_beats_a(
            n_visitors_a=row["n_visitors_a"],
            n_conversions_a=row["n_conversions_a"],
            n_visitors_b=row["n_visitors_b"],
            n_conversions_b=row["n_conversions_b"],
            rng=rng,
        )

        if p_b_beats_a >= UPPER_THRESHOLD:
            decided, decision_checkpoint = True, row["checkpoint_pct"]
            predicted_winner, prob_at_decision = "B", p_b_beats_a
            break
        elif p_b_beats_a <= LOWER_THRESHOLD:
            decided, decision_checkpoint = True, row["checkpoint_pct"]
            predicted_winner, prob_at_decision = "A", p_b_beats_a
            break

    if not decided:
        # Never confidently decided -> call it at 100% of data using the final probability
        predicted_winner = "B" if p_b_beats_a > 0.5 else "A"
        prob_at_decision = p_b_beats_a

    correct = (predicted_winner == true_winner) or (
        true_winner == "tie"  # ties are inherently ambiguous, don't penalize either call
    )

    return {
        "experiment_id": exp_df["experiment_id"].iloc[0],
        "true_winner": true_winner,
        "predicted_winner": predicted_winner,
        "decision_checkpoint_pct": decision_checkpoint,
        "prob_at_decision": prob_at_decision,
        "correct": correct,
    }


def run_evaluation(simulated_df: pd.DataFrame, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    results = []
    for exp_id, exp_df in simulated_df.groupby("experiment_id"):
        results.append(evaluate_experiment(exp_df, rng))
    return pd.DataFrame(results)


def summarize(results_df: pd.DataFrame) -> dict:
    accuracy = results_df["correct"].mean()
    avg_checkpoint = results_df["decision_checkpoint_pct"].mean()
    pct_stopped_early = (results_df["decision_checkpoint_pct"] < 1.0).mean()
    avg_data_saved = 1 - avg_checkpoint  # fraction of traffic saved on average

    return {
        "accuracy_vs_true_winner": round(accuracy, 4),
        "avg_decision_checkpoint_pct_of_traffic": round(avg_checkpoint, 4),
        "pct_experiments_stopped_early": round(pct_stopped_early, 4),
        "avg_pct_traffic_saved": round(avg_data_saved, 4),
    }


if __name__ == "__main__":
    sim_df = pd.read_csv(os.path.join(BASE_DIR, "data", "simulated_experiments.csv"))
    results_df = run_evaluation(sim_df)
    results_df.to_csv(os.path.join(BASE_DIR, "results", "early_stopping_results.csv"), index=False)

    summary = summarize(results_df)
    print("=== Bayesian Early Stopping — Evaluation Summary ===")
    for k, v in summary.items():
        print(f"{k}: {v}")

    pd.Series(summary).to_json(os.path.join(BASE_DIR, "results", "early_stopping_summary.json"))
