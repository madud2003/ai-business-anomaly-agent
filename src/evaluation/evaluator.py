"""Compatibility API and CLI entry point for offline evaluations."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from src.evaluation.benchmark_runner import (
    DEFAULT_LEGACY_REPORT_PATH,
    DEFAULT_REPORT_DIR,
    main as benchmark_main,
    run_benchmark,
)
from src.evaluation.data_validation_evaluator import (
    evaluate_data_validation_case,
)
from src.evaluation.dataset_loader import (
    DEFAULT_DATASET_PATH,
    EvaluationDatasetError,
    load_golden_dataset,
)
from src.evaluation.detection_evaluator import evaluate_detection_case
from src.evaluation.reasoning_evaluator import evaluate_reasoning_case
from src.evaluation.reliability_evaluator import (
    evaluate_reliability_case,
)
from src.evaluation.tool_evaluator import evaluate_tool_case


DEFAULT_REPORT_PATH = DEFAULT_LEGACY_REPORT_PATH


def run_evaluation(
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    report_path: str | Path = DEFAULT_REPORT_PATH,
) -> dict[str, Any]:
    output_path = Path(report_path)
    return run_benchmark(
        dataset_path,
        output_path.parent / "evaluations",
        legacy_report_path=output_path,
    )


def _evaluate_detection_case(case: Mapping[str, Any]) -> dict[str, Any]:
    return evaluate_detection_case(case)


def _evaluate_reasoning_case(case: Mapping[str, Any]) -> dict[str, Any]:
    return evaluate_reasoning_case(case)


def _evaluate_tool_case(case: Mapping[str, Any]) -> dict[str, Any]:
    return evaluate_tool_case(case)


def _evaluate_reliability_case(case: Mapping[str, Any]) -> dict[str, Any]:
    return evaluate_reliability_case(case)


def _evaluate_data_validation_case(case: Mapping[str, Any]) -> dict[str, Any]:
    return evaluate_data_validation_case(case)


def main() -> None:
    benchmark_main()


if __name__ == "__main__":
    main()
