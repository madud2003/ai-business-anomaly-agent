import pandas as pd

def detect_statistical_anomalies(df, threshold=3):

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

        zscore_column = f"{metric}_zscore"

        if zscore_column not in df.columns:
            continue

        zscore = df[zscore_column]

        severity = pd.Series(
            "Normal",
            index=df.index,
            dtype="object"
        )

        severity[zscore.abs() >= 2] = "Moderate"

        severity[zscore.abs() >= threshold] = "Anomaly"

        metric_results = pd.DataFrame({
            "date": df["date"],
            "metric": metric,
            "current_value": df[metric],
            "zscore": zscore,
            "severity": severity
        })

        results.append(metric_results)

    if not results:
        return pd.DataFrame()

    return pd.concat(results, ignore_index=True)