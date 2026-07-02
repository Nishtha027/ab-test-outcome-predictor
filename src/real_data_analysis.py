"""
real_data_analysis.py
-----------------------
Applies the Bayesian model to the REAL Kaggle dataset:
"Marketing A/B Testing" by faviovaz
https://www.kaggle.com/datasets/faviovaz/marketing-ab-testing

Expected columns in marketing_AB.csv:
    Unnamed: 0, user id, test group ('ad'/'psa'), converted (True/False),
    total ads, most ads day, most ads hour

The real dataset is a single static snapshot (no built-in timestamps per
conversion), so we use `most ads day` as a proxy for "the order in which
data would have arrived" and replay the experiment day-by-day to see how the
Bayesian probability would have evolved in real time — i.e. we simulate what
it would have looked like to run this analysis live, using real users.
"""

import os
import pandas as pd
import numpy as np

from bayesian_model import prob_b_beats_a, credible_interval

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

DAY_ORDER = [
    "Monday", "Tuesday", "Wednesday", "Thursday",
    "Friday", "Saturday", "Sunday",
]


def load_data(path: str = None) -> pd.DataFrame:
    if path is None:
        path = os.path.join(BASE_DIR, "data", "raw", "marketing_AB.csv")
    df = pd.read_csv(path)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    # normalize dtypes
    df["converted"] = df["converted"].astype(bool)
    return df


def run_day_by_day_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Treat variant A = 'psa' (control/public service announcement),
    variant B = 'ad' (the treatment/experiment group).
    Replay cumulative data day by day using `most_ads_day` as the arrival order.
    """
    rng = np.random.default_rng(3)
    rows = []
    cum_a_visitors = cum_a_conv = cum_b_visitors = cum_b_conv = 0

    for day in [d for d in DAY_ORDER if d in df["most_ads_day"].unique()]:
        day_df = df[df["most_ads_day"] == day]

        a_day = day_df[day_df["test_group"] == "psa"]
        b_day = day_df[day_df["test_group"] == "ad"]

        cum_a_visitors += len(a_day)
        cum_a_conv += int(a_day["converted"].sum())
        cum_b_visitors += len(b_day)
        cum_b_conv += int(b_day["converted"].sum())

        p_b_beats_a = prob_b_beats_a(
            cum_a_visitors, cum_a_conv, cum_b_visitors, cum_b_conv, rng=rng
        )

        rows.append(
            {
                "day": day,
                "cum_visitors_a_psa": cum_a_visitors,
                "cum_conv_a_psa": cum_a_conv,
                "rate_a_psa": cum_a_conv / cum_a_visitors if cum_a_visitors else np.nan,
                "cum_visitors_b_ad": cum_b_visitors,
                "cum_conv_b_ad": cum_b_conv,
                "rate_b_ad": cum_b_conv / cum_b_visitors if cum_b_visitors else np.nan,
                "p_ad_beats_psa": p_b_beats_a,
            }
        )

    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = load_data()
    print(f"Loaded {len(df):,} rows. Groups: {df['test_group'].value_counts().to_dict()}")

    daily = run_day_by_day_analysis(df)
    daily.to_csv(os.path.join(BASE_DIR, "results", "real_data_daily_bayesian.csv"), index=False)
    print(daily)

    final = daily.iloc[-1]
    lo, hi = credible_interval(int(final["cum_visitors_b_ad"]), int(final["cum_conv_b_ad"]))
    print(f"\nFinal P(ad beats psa) = {final['p_ad_beats_psa']:.4f}")
    print(f"Final 95% credible interval for ad's true conversion rate: [{lo:.4f}, {hi:.4f}]")

    # Estimate how early we WOULD have stopped, applying the same 0.95/0.05 rule
    early_hit = daily[(daily["p_ad_beats_psa"] >= 0.95) | (daily["p_ad_beats_psa"] <= 0.05)]
    if not early_hit.empty:
        first_day = early_hit.iloc[0]["day"]
        print(f"\nUsing a 95% confidence threshold, we could have called a winner "
              f"as early as: {first_day} (out of {len(daily)} days of data)")
    else:
        print("\nThreshold never crossed — real effect size here may be small; "
              "would have run the full test.")
