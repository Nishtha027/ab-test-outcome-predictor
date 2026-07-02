"""
make_plots.py
-------------
Generates the summary visualizations used in the README, from the results
produced by early_stopping.py and classifier.py. Run this after those two.
"""

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def main():
    results = pd.read_csv(os.path.join(BASE_DIR, "results", "early_stopping_results.csv"))
    acc_df = pd.read_csv(
        os.path.join(BASE_DIR, "results", "classifier_accuracy_by_checkpoint.csv"), index_col=0
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].hist(
        results["decision_checkpoint_pct"] * 100, bins=10, color="steelblue", edgecolor="white"
    )
    axes[0].set_xlabel("% of traffic used before decision")
    axes[0].set_ylabel("Number of experiments")
    axes[0].set_title("When did Bayesian early stopping call a winner?")

    acc_df.T[["logistic_regression", "random_forest"]].plot(ax=axes[1], marker="o")
    axes[1].set_xlabel("Checkpoint (% of traffic)")
    axes[1].set_ylabel("Accuracy predicting final winner")
    axes[1].set_title("Classifier accuracy vs. how early we predict")
    axes[1].set_ylim(0.5, 1.0)

    plt.tight_layout()
    out_path = os.path.join(BASE_DIR, "results", "summary_plots.png")
    plt.savefig(out_path, dpi=150)
    print(f"Saved plot -> {out_path}")


if __name__ == "__main__":
    main()
