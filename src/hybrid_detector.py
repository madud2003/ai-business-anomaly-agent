
import pandas as pd


def detect_hybrid_anomalies(df):

    metrics = [
        "revenue",
        "orders",
        "traffic",
        "conversion_rate",
        "marketing_spend",
        "refunds"
    ]

    results = []

    for metric in metrics:

        baseline_column = f"{metric}_baseline_7d"
        zscore_column = f"{metric}_zscore"
        mad_column = f"{metric}_modified_zscore"

        required_columns = [
            baseline_column,
            zscore_column,
            mad_column
        ]

        if not all(column in df.columns for column in required_columns):
            continue

        baseline = df[baseline_column]

        percentage_deviation = (
            (df[metric] - baseline) /
            baseline.replace(0, float("nan"))
        ) * 100

        zscore = df[zscore_column]
        modified_zscore = df[mad_column]

        # Individual detector votes
        percentage_vote = percentage_deviation.abs() >= 20

        zscore_vote = zscore.abs() >= 3

        mad_vote = modified_zscore.abs() > 3.5

        # Treat unavailable detector results as non-votes
        percentage_vote = percentage_vote.fillna(False)
        zscore_vote = zscore_vote.fillna(False)
        mad_vote = mad_vote.fillna(False)

        # Count votes
        votes = (
            percentage_vote.astype(int)
            + zscore_vote.astype(int)
            + mad_vote.astype(int)
        )

        # Unified severity
        severity = pd.Series(
            "Normal",
            index=df.index,
            dtype="object"
        )

        severity[votes == 1] = "Moderate"

        severity[votes == 2] = "Anomaly"

        severity[votes == 3] = "Strong Anomaly"

        metric_results = pd.DataFrame({
            "date": df["date"],
            "metric": metric,
            "current_value": df[metric],
            "baseline": baseline,
            "percentage_deviation": percentage_deviation,
            "zscore": zscore,
            "modified_zscore": modified_zscore,
            "percentage_vote": percentage_vote,
            "zscore_vote": zscore_vote,
            "mad_vote": mad_vote,
            "votes": votes,
            "severity": severity
        })

        results.append(metric_results)

    if not results:
        return pd.DataFrame()

    return pd.concat(results, ignore_index=True)
