"""
classifier.py
--------------
A second, complementary approach to the same problem: instead of a fixed
Bayesian probability threshold, train a supervised classifier on EARLY
checkpoint features (10%, 25% of traffic) to predict the FINAL true winner.

This lets us directly compare "hand-crafted Bayesian rule" vs "learned model"
— a good comparison to be able to explain in an interview.
"""

import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

from bayesian_model import prob_b_beats_a


def build_feature_table(simulated_df: pd.DataFrame, checkpoint_pct: float) -> pd.DataFrame:
    """
    For a given checkpoint (e.g. 0.10 = 10% of traffic seen), build a feature
    row per experiment: conversion rates so far, sample size, and the current
    Bayesian P(B>A) as an engineered feature. Label = the TRUE final winner
    (known because this is simulated data).
    """
    rng = np.random.default_rng(11)
    rows = []
    for exp_id, exp_df in simulated_df.groupby("experiment_id"):
        row = exp_df[exp_df["checkpoint_pct"] == checkpoint_pct]
        if row.empty:
            continue
        row = row.iloc[0]

        rate_a = row["n_conversions_a"] / row["n_visitors_a"]
        rate_b = row["n_conversions_b"] / row["n_visitors_b"]

        p_b_beats_a = prob_b_beats_a(
            n_visitors_a=row["n_visitors_a"],
            n_conversions_a=row["n_conversions_a"],
            n_visitors_b=row["n_visitors_b"],
            n_conversions_b=row["n_conversions_b"],
            rng=rng,
        )

        rows.append(
            {
                "experiment_id": exp_id,
                "rate_a": rate_a,
                "rate_b": rate_b,
                "rate_diff": rate_b - rate_a,
                "n_visitors": row["n_visitors_a"],
                "p_b_beats_a": p_b_beats_a,
                "true_winner_is_b": 1 if row["true_winner"] == "B" else 0,
            }
        )

    return pd.DataFrame(rows)


def train_and_evaluate(features_df: pd.DataFrame) -> dict:
    X = features_df[["rate_a", "rate_b", "rate_diff", "n_visitors", "p_b_beats_a"]]
    y = features_df["true_winner_is_b"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    models = {
        "logistic_regression": LogisticRegression(max_iter=1000),
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=42),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        results[name] = {
            "accuracy": round(acc, 4),
            "report": classification_report(y_test, preds, output_dict=False),
        }
    return results


BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

if __name__ == "__main__":
    sim_df = pd.read_csv(os.path.join(BASE_DIR, "data", "simulated_experiments.csv"))

    print("=== Classifier accuracy at different checkpoints (early prediction power) ===")
    all_summary = {}
    for pct in (0.10, 0.25, 0.50, 0.75, 1.00):
        feats = build_feature_table(sim_df, checkpoint_pct=pct)
        results = train_and_evaluate(feats)
        best_model = max(results, key=lambda k: results[k]["accuracy"])
        print(f"Checkpoint {int(pct*100)}% of traffic -> best model: {best_model}, "
              f"accuracy: {results[best_model]['accuracy']}")
        all_summary[f"{int(pct*100)}pct"] = {k: v["accuracy"] for k, v in results.items()}

    pd.DataFrame(all_summary).to_csv(
        os.path.join(BASE_DIR, "results", "classifier_accuracy_by_checkpoint.csv")
    )
