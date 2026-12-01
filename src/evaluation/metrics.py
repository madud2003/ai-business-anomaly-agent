from collections.abc import Sequence
from typing import Any


def calculate_precision(true_positives: int, false_positives: int) -> float | None:
    denominator = true_positives + false_positives
    return true_positives / denominator if denominator else None


def calculate_recall(true_positives: int, false_negatives: int) -> float | None:
    denominator = true_positives + false_negatives
    return true_positives / denominator if denominator else None


def calculate_f1(
    true_positives: int,
    false_positives: int,
    false_negatives: int,
) -> float | None:
    denominator = 2 * true_positives + false_positives + false_negatives
    return 2 * true_positives / denominator if denominator else None


def calculate_accuracy(
    true_positives: int,
    true_negatives: int,
    false_positives: int,
    false_negatives: int,
) -> float | None:
    total = (
        true_positives
        + true_negatives
        + false_positives
        + false_negatives
    )
    return (
        (true_positives + true_negatives) / total
        if total
        else None
    )


def calculate_specificity(
    true_negatives: int,
    false_positives: int,
) -> float | None:
    denominator = true_negatives + false_positives
    return true_negatives / denominator if denominator else None


def calculate_false_positive_rate(
    true_negatives: int,
    false_positives: int,
) -> float | None:
    denominator = true_negatives + false_positives
    return false_positives / denominator if denominator else None


def calculate_detection_metrics(
    ground_truth: Sequence[bool | int] | None,
    predictions: Sequence[bool | int],
) -> dict[str, Any]:
    predicted_labels = _normalize_labels(predictions, "predictions")

    if ground_truth is None:
        return {
            "sample_count": None,
            "confusion_matrix": None,
            "metrics": {
                name: None
                for name in (
                    "precision",
                    "recall",
                    "f1",
                    "accuracy",
                    "specificity",
                    "false_positive_rate",
                )
            },
            "unavailable_reason": (
                "Ground-truth labels were not supplied; detection metrics "
                "cannot be calculated."
            ),
        }

    actual_labels = _normalize_labels(ground_truth, "ground_truth")
    if len(actual_labels) != len(predicted_labels):
        raise ValueError(
            "ground_truth and predictions must have equal lengths."
        )

    true_positives = sum(
        actual and predicted
        for actual, predicted in zip(actual_labels, predicted_labels)
    )
    true_negatives = sum(
        not actual and not predicted
        for actual, predicted in zip(actual_labels, predicted_labels)
    )
    false_positives = sum(
        not actual and predicted
        for actual, predicted in zip(actual_labels, predicted_labels)
    )
    false_negatives = sum(
        actual and not predicted
        for actual, predicted in zip(actual_labels, predicted_labels)
    )

    metrics = {
        "precision": calculate_precision(true_positives, false_positives),
        "recall": calculate_recall(true_positives, false_negatives),
        "f1": calculate_f1(
            true_positives,
            false_positives,
            false_negatives,
        ),
        "accuracy": calculate_accuracy(
            true_positives,
            true_negatives,
            false_positives,
            false_negatives,
        ),
        "specificity": calculate_specificity(
            true_negatives,
            false_positives,
        ),
        "false_positive_rate": calculate_false_positive_rate(
            true_negatives,
            false_positives,
        ),
    }
    undefined_reasons = {
        name: _undefined_reason(
            name,
            true_positives,
            true_negatives,
            false_positives,
            false_negatives,
        )
        for name, value in metrics.items()
        if value is None
    }

    return {
        "sample_count": len(actual_labels),
        "confusion_matrix": {
            "true_positives": true_positives,
            "false_positives": false_positives,
            "true_negatives": true_negatives,
            "false_negatives": false_negatives,
        },
        "metrics": metrics,
        "undefined_reasons": undefined_reasons,
    }


def _normalize_labels(
    labels: Sequence[bool | int],
    label_name: str,
) -> list[bool]:
    if isinstance(labels, (str, bytes)) or not isinstance(labels, Sequence):
        raise TypeError(f"{label_name} must be a sequence of boolean labels.")

    normalized = []
    for label in labels:
        if type(label) not in (bool, int) or label not in (False, True, 0, 1):
            raise ValueError(
                f"{label_name} must contain only boolean or 0/1 labels."
            )
        normalized.append(bool(label))
    return normalized


def _undefined_reason(
    metric: str,
    true_positives: int,
    true_negatives: int,
    false_positives: int,
    false_negatives: int,
) -> str:
    if (
        true_positives
        + true_negatives
        + false_positives
        + false_negatives
        == 0
    ):
        return "No labeled evaluation examples were provided."
    if metric == "precision":
        return "There were no predicted positive anomalies."
    if metric == "recall":
        return "There were no ground-truth positive anomalies."
    if metric == "f1":
        return "There were no positive anomaly labels or predictions."
    if metric in {"specificity", "false_positive_rate"}:
        return "There were no ground-truth negative examples."
    return "Accuracy requires at least one labeled evaluation example."
