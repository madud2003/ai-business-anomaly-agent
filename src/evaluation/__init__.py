"""Offline evaluation tools for the AI Business Anomaly Agent."""

from typing import Any

from src.evaluation.metrics import (
    calculate_accuracy,
    calculate_detection_metrics,
    calculate_f1,
    calculate_false_positive_rate,
    calculate_precision,
    calculate_recall,
    calculate_specificity,
)

__all__ = [
    "EvaluationDatasetError",
    "calculate_accuracy",
    "calculate_detection_metrics",
    "calculate_f1",
    "calculate_false_positive_rate",
    "calculate_precision",
    "calculate_recall",
    "calculate_specificity",
    "load_golden_dataset",
    "run_benchmark",
    "run_evaluation",
]


def __getattr__(name: str) -> Any:
    if name in {
        "EvaluationDatasetError",
        "load_golden_dataset",
        "run_evaluation",
    }:
        from src.evaluation import evaluator

        return getattr(evaluator, name)
    if name == "run_benchmark":
        from src.evaluation.benchmark_runner import run_benchmark

        return run_benchmark
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
