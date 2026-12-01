from collections.abc import Mapping
import math
from typing import Any

import pandas as pd

from src.anomaly_detector import detect_anomalies
from src.evaluation.dataset_loader import EvaluationDatasetError
from src.evaluation.metrics import calculate_detection_metrics
from src.hybrid_detector import detect_hybrid_anomalies
from src.mad_detector import detect_mad_anomalies
from src.metric_analyzer import analyze_metrics
from src.statistical_detector import detect_statistical_anomalies


METRICS = (
    "revenue",
    "orders",
    "traffic",
    "conversion_rate",
    "marketing_spend",
    "refunds",
)
DETECTED_SEVERITIES = {"Anomaly", "Strong Anomaly"}
DETECTORS = {
    "rolling_zscore": detect_statistical_anomalies,
    "mad": detect_mad_anomalies,
    "hybrid": detect_hybrid_anomalies,
    "percentage_deviation": detect_anomalies,
}


def evaluate_detection_case(case: Mapping[str, Any]) -> dict[str, Any]:
    inputs = case.get("input")
    if not isinstance(inputs, Mapping):
        raise EvaluationDatasetError("Detection input must be an object.")

    series_by_metric = inputs.get("series_by_metric")
    if series_by_metric is None:
        metric = inputs.get("metric")
        values = inputs.get("values")
        labels = inputs.get("ground_truth")
        if not isinstance(metric, str):
            raise EvaluationDatasetError(
                f"Detection case {case['id']} needs a metric."
            )
        series_by_metric = {metric: values}
        ground_truth_by_metric = {metric: labels}
    else:
        ground_truth_by_metric = inputs.get("ground_truth_by_metric")

    if (
        not isinstance(series_by_metric, Mapping)
        or not series_by_metric
        or not isinstance(ground_truth_by_metric, Mapping)
        or not ground_truth_by_metric
    ):
        raise EvaluationDatasetError(
            f"Detection case {case['id']} needs labeled metric series."
        )

    validated_series = {}
    length = None
    for metric, values in series_by_metric.items():
        if metric not in METRICS:
            raise EvaluationDatasetError(
                f"Unsupported detection metric: {metric}."
            )
        if (
            not isinstance(values, list)
            or not values
            or any(
                value is not None
                and (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                )
                for value in values
            )
        ):
            raise EvaluationDatasetError(
                f"Series for {metric} must contain finite numeric values or null."
            )
        if length is None:
            length = len(values)
        elif len(values) != length:
            raise EvaluationDatasetError(
                "All detection metric series must have equal lengths."
            )
        validated_series[metric] = values

    if length is None:
        raise EvaluationDatasetError("Detection data is empty.")

    labels_by_metric = {}
    for metric, labels in ground_truth_by_metric.items():
        if metric not in validated_series:
            raise EvaluationDatasetError(
                f"Ground-truth labels have no matching series for {metric}."
            )
        if not isinstance(labels, list) or len(labels) != length:
            raise EvaluationDatasetError(
                f"Ground-truth labels for {metric} must match its series."
            )
        if any(label is not None and type(label) is not bool for label in labels):
            raise EvaluationDatasetError(
                f"Ground-truth labels for {metric} must be booleans or null."
            )
        labels_by_metric[metric] = labels

    dates = pd.date_range("2025-01-01", periods=length, freq="D")
    baseline_values = [100.0] * length
    frame = pd.DataFrame({
        "date": dates,
        **{
            metric: validated_series.get(metric, baseline_values)
            for metric in METRICS
        },
    })
    analyzed = analyze_metrics(frame)
    date_indexes = {
        pd.Timestamp(date): index
        for index, date in enumerate(dates)
    }

    predictions_by_detector = {}
    metrics_by_detector = {}
    anomalies_by_detector = {}
    severities_by_detector = {}
    expected_events = set()
    labels = []
    labeled_keys = []
    for metric, metric_labels in labels_by_metric.items():
        for index, expected in enumerate(metric_labels):
            if expected is None:
                continue
            labels.append(expected)
            labeled_keys.append((metric, index))
            if expected:
                expected_events.add((metric, index))

    for detector_name, detector in DETECTORS.items():
        output = detector(analyzed)
        predicted_keys = set()
        severity_by_key = {}
        if not output.empty:
            for _, row in output.iterrows():
                date = pd.Timestamp(row["date"])
                key = (row["metric"], date_indexes[date])
                severity_by_key[key] = row["severity"]
                if row["severity"] in DETECTED_SEVERITIES:
                    predicted_keys.add(key)

        predictions = [
            (metric, index) in predicted_keys
            for metric, index in labeled_keys
        ]
        severities_by_detector[detector_name] = severity_by_key
        predictions_by_detector[detector_name] = predictions
        metrics_by_detector[detector_name] = calculate_detection_metrics(
            labels,
            predictions,
        )
        anomalies_by_detector[detector_name] = [
            {"metric": metric, "index": index}
            for metric, index in sorted(
                key for key in predicted_keys
                if key[0] in labels_by_metric
            )
        ]

    declared_events = {
        (event.get("metric"), event.get("index"))
        for event in case.get("expected_anomalies", [])
    }
    if declared_events != expected_events:
        raise EvaluationDatasetError(
            f"Declared anomalies do not match labels in case {case['id']}."
        )

    hybrid_predictions = predictions_by_detector["hybrid"]
    expected_severity = case.get("scoring_criteria", {}).get(
        "expected_hybrid_severity"
    )
    severity_passed = True
    if expected_severity is not None:
        severity_key = (
            case["scoring_criteria"].get("severity_metric"),
            case["scoring_criteria"].get("severity_index"),
        )
        severity_passed = (
            severities_by_detector["hybrid"].get(severity_key)
            == expected_severity
        )
    return {
        "test_id": case["id"],
        "category": "detection",
        "passed": labels == hybrid_predictions and severity_passed,
        "labels": labels,
        "predictions": hybrid_predictions,
        "detector_predictions": predictions_by_detector,
        "metrics_by_detector": metrics_by_detector,
        "severities_by_detector": {
            detector_name: [
                {
                    "metric": metric,
                    "index": index,
                    "severity": severity,
                }
                for (metric, index), severity in severities.items()
                if metric in labels_by_metric
            ]
            for detector_name, severities in severities_by_detector.items()
        },
        "expected_anomalies": [
            {"metric": metric, "index": index}
            for metric, index in sorted(expected_events)
        ],
        "predicted_anomalies_by_detector": anomalies_by_detector,
        "evaluation_method": "existing_detectors_on_synthetic_labeled_data",
    }
