import pandas as pd


def detect_mad_anomalies(df, threshold=3.5):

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

        column = f"{metric}_modified_zscore"

        if column not in df.columns:
            continue

        modified_zscore = df[column]

        severity = pd.Series(
            "Normal",
            index=df.index,
            dtype="object"
        )

        severity[
            modified_zscore.abs() > threshold
        ] = "Anomaly"

        metric_results = pd.DataFrame({
            "date": df["date"],
            "metric": metric,
            "current_value": df[metric],
            "modified_zscore": modified_zscore,
            "severity": severity
        })

        results.append(metric_results)

    if not results:
        return pd.DataFrame()

    return pd.concat(results, ignore_index=True)