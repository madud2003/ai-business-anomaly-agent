
import pandas as pd
import numpy as np


def calculate_mad(values):

    median = np.median(values)

    absolute_deviations = np.abs(values - median)

    return np.median(absolute_deviations)


def analyze_metrics(df):

    df = df.copy()

    df["date"] = pd.to_datetime(df["date"])

    df = df.sort_values("date").reset_index(drop=True)

    metrics = [
        "revenue",
        "orders",
        "traffic",
        "conversion_rate",
        "marketing_spend",
        "refunds"
    ]

    for metric in metrics:

        # Previous day's value
        df[f"{metric}_previous"] = df[metric].shift(1)

        # Absolute change
        df[f"{metric}_change"] = (
            df[metric] - df[f"{metric}_previous"]
        )

        # Percentage change
        df[f"{metric}_change_pct"] = (
            df[f"{metric}_change"] /
            df[f"{metric}_previous"].replace(0, float("nan"))
        ) * 100

        # Rolling mean
        df[f"{metric}_baseline_7d"] = (
            df[metric]
            .shift(1)
            .rolling(window=7, min_periods=3)
            .mean()
        )

        # Rolling standard deviation
        df[f"{metric}_rolling_std"] = (
            df[metric]
            .shift(1)
            .rolling(window=7, min_periods=3)
            .std()
        )

        # Z-score
        df[f"{metric}_zscore"] = (
            df[metric] - df[f"{metric}_baseline_7d"]
        ) / df[f"{metric}_rolling_std"].replace(
            0, float("nan")
        )

        # Rolling median
        df[f"{metric}_median_7d"] = (
            df[metric]
            .shift(1)
            .rolling(window=7, min_periods=3)
            .median()
        )

        # Rolling MAD
        df[f"{metric}_rolling_mad"] = (
            df[metric]
            .shift(1)
            .rolling(window=7, min_periods=3)
            .apply(calculate_mad, raw=True)
        )

        # Modified Z-score
        df[f"{metric}_modified_zscore"] = (
            0.6745 *
            (
                df[metric] - df[f"{metric}_median_7d"]
            ) /
            df[f"{metric}_rolling_mad"].replace(
                0, float("nan")
            )
        )

    return df
