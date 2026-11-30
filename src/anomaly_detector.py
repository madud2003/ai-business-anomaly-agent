import pandas as pd


def detect_anomalies(df, moderate_threshold=10, anomaly_threshold=20):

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

        if baseline_column not in df.columns:
            continue

        baseline = df[baseline_column]

        # Calculate percentage deviation from baseline
        deviation_pct = (
            (df[metric] - baseline) /
            baseline.replace(0, float("nan"))
        ) * 100

        # Determine severity
        severity = pd.Series(
            "Normal",
            index=df.index,
            dtype="object"
        )

        severity[
            deviation_pct.abs() >= moderate_threshold
        ] = "Moderate"

        severity[
            deviation_pct.abs() >= anomaly_threshold
        ] = "Anomaly"

        # Build result table
        metric_results = pd.DataFrame({
            "date": df["date"],
            "metric": metric,
            "current_value": df[metric],
            "baseline": baseline,
            "deviation_pct": deviation_pct,
            "severity": severity
        })

        results.append(metric_results)

    if not results:
        return pd.DataFrame()

    anomaly_report = pd.concat(
        results,
        ignore_index=True
    )

    return anomaly_report