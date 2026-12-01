from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import argparse
from pathlib import Path
from typing import Any
from uuid import uuid4

from src.evaluation.data_validation_evaluator import (
    evaluate_data_validation_case,
)
from src.evaluation.dataset_loader import (
    DEFAULT_DATASET_PATH,
    EvaluationDatasetError,
    cases_for_category,
    load_category_indexes,
    load_golden_dataset,
)
from src.evaluation.detection_evaluator import (
    DETECTORS,
    evaluate_detection_case,
)
from src.evaluation.metrics import calculate_detection_metrics
from src.evaluation.reasoning_evaluator import evaluate_reasoning_case
from src.evaluation.regression_evaluator import (
    DEFAULT_REGRESSION_THRESHOLDS,
    compare_reports,
    load_baseline,
    save_baseline,
)
from src.evaluation.reliability_evaluator import (
    evaluate_reliability_case,
)
from src.evaluation.report_generator import write_report
from src.evaluation.scorecard import (
    DEFAULT_DIMENSION_WEIGHTS,
    build_quality_scorecard,
)
from src.evaluation.tool_evaluator import evaluate_tool_case


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports" / "evaluations"
DEFAULT_LEGACY_REPORT_PATH = PROJECT_ROOT / "reports" / "evaluation_report.json"
DETECTOR_LABELS = {
    "rolling_zscore": "Existing statistical detector (rolling Z-score)",
    "mad": "Existing MAD detector",
    "hybrid": "Existing hybrid detector",
    "percentage_deviation": "Existing percentage-deviation detector",
}


def run_benchmark(
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    report_dir: str | Path = DEFAULT_REPORT_DIR,
    *,
    baseline_path: str | Path | None = None,
    save_baseline_path: str | Path | None = None,
    overwrite_baseline: bool = False,
    regression_thresholds: Mapping[str, float] | None = None,
    dimension_weights: Mapping[str, float] | None = None,
    legacy_report_path: str | Path | None = None,
) -> dict[str, Any]:
    if save_baseline_path is not None:
        target = Path(save_baseline_path)
        if target.exists() and not overwrite_baseline:
            raise FileExistsError(
                f"Baseline already exists: {target}; explicit overwrite is "
                "required to replace it."
            )

    dataset = load_golden_dataset(dataset_path)
    category_indexes = load_category_indexes(dataset, dataset_path)
    results = []
    for category, case_ids in category_indexes.items():
        for case in cases_for_category(dataset, case_ids):
            try:
                result = _run_case(case)
            except Exception as error:
                result = {
                    "test_id": case["id"],
                    "category": category,
                    "passed": False,
                    "error": {
                        "type": type(error).__name__,
                        "message": str(error),
                    },
                }
            result["critical"] = bool(case.get("critical", False))
            results.append(result)

    detection_results = [
        result
        for result in results
        if result.get("category") == "detection"
        and "detector_predictions" in result
    ]
    detection_benchmarks = _aggregate_detection(detection_results)
    detection_metrics = detection_benchmarks.get(
        "hybrid",
        _unavailable_detector_result(),
    )
    reasoning_scores = [
        result["score"]
        for result in results
        if result.get("category") == "reasoning" and "score" in result
    ]
    tool_results = [
        result
        for result in results
        if result.get("category") == "tool" and "score" in result
    ]
    tool_scores = [result["score"] for result in tool_results]
    reliability_scores = [
        result["score"]
        for result in results
        if result.get("category") == "reliability" and "score" in result
    ]
    data_validation = [
        result for result in results
        if result.get("category") == "data_validation"
    ]
    passed_cases = sum(result.get("passed") is True for result in results)
    errors = [
        {
            "test_id": result["test_id"],
            **result["error"],
        }
        for result in results
        if "error" in result
    ]
    warnings = [
        "All fixtures and business inputs are synthetic; results do not "
        "establish real-world performance.",
        "Tool scenarios use scripted providers and patched dispatcher "
        "dependencies; they do not measure model tool-selection quality.",
        "Reasoning scores are deterministic rubric scores, not LLM-judge "
        "or free-form language-quality evaluations.",
        "Runtime benchmarks are omitted because timings from this small "
        "synthetic suite are not treated as reproducible performance data.",
    ]
    run_id = uuid4().hex
    report: dict[str, Any] = {
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "dataset_version": dataset.get("version"),
        "dataset_name": dataset.get("dataset_name"),
        "configuration": {
            "mode": "offline",
            "external_provider_calls": False,
            "detectors": list(DETECTORS),
            "dimension_weights": dict(
                DEFAULT_DIMENSION_WEIGHTS
                if dimension_weights is None
                else dimension_weights
            ),
            "regression_thresholds": dict(
                regression_thresholds or DEFAULT_REGRESSION_THRESHOLDS
            ),
        },
        "total_cases": len(results),
        "total_test_cases": len(results),
        "passed_cases": passed_cases,
        "failed_cases": len(results) - passed_cases,
        "failed_test_cases": len(results) - passed_cases,
        "skipped_cases": 0,
        "case_counts_by_category": {
            category: len(case_ids)
            for category, case_ids in category_indexes.items()
        },
        "detection_benchmarks": detection_benchmarks,
        "detection_metrics": detection_metrics,
        "reasoning_scores": reasoning_scores,
        "reasoning_evaluation": _aggregate_scores(reasoning_scores),
        "tool_evaluation": _aggregate_tool_results(tool_results),
        "reliability_evaluation": _aggregate_scores(reliability_scores),
        "data_validation": {
            "total_cases": len(data_validation),
            "passed_cases": sum(
                item.get("passed") is True for item in data_validation
            ),
            "failed_cases": sum(
                item.get("passed") is not True for item in data_validation
            ),
        },
        "regression_results": {},
        "scorecard": {},
        "warnings": warnings,
        "errors": errors,
        "per_test_results": results,
    }

    if baseline_path is None:
        report["regression_results"] = compare_reports(report, None)
    else:
        try:
            baseline = load_baseline(baseline_path)
            report["regression_results"] = compare_reports(
                report,
                baseline,
                regression_thresholds,
            )
        except ValueError as error:
            report["regression_results"] = {
                "status": "invalid_baseline",
                "baseline_metrics": None,
                "current_metrics": {},
                "differences": {},
                "failed_checks": [],
                "warnings": [str(error)],
            }
            report["errors"].append({
                "test_id": "regression-baseline",
                "type": type(error).__name__,
                "message": str(error),
            })

    report["scorecard"] = build_quality_scorecard(
        report,
        dimension_weights,
    )
    report["warnings"].extend(report["scorecard"]["warnings"])
    report["warnings"] = list(dict.fromkeys(report["warnings"]))

    if save_baseline_path is not None:
        saved_path = save_baseline(
            report,
            save_baseline_path,
            overwrite=overwrite_baseline,
        )
        report["baseline_saved_to"] = str(saved_path)

    write_report(
        report,
        report_dir,
        legacy_report_path=legacy_report_path,
    )
    return report


def _run_case(case: Mapping[str, Any]) -> dict[str, Any]:
    evaluators = {
        "detection": evaluate_detection_case,
        "reasoning": evaluate_reasoning_case,
        "tool": evaluate_tool_case,
        "reliability": evaluate_reliability_case,
        "data_validation": evaluate_data_validation_case,
    }
    category = case["category"]
    evaluator = evaluators.get(category)
    if evaluator is None:
        raise EvaluationDatasetError(
            f"Unsupported evaluation category: {category}."
        )
    return evaluator(case)


def _aggregate_detection(
    results: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    benchmarks = {}
    for detector_name in DETECTORS:
        labels = [
            label
            for result in results
            for label in result["labels"]
        ]
        predictions = [
            prediction
            for result in results
            for prediction in result["detector_predictions"][detector_name]
        ]
        metrics = calculate_detection_metrics(
            labels if labels else None,
            predictions,
        )
        benchmarks[detector_name] = {
            "display_name": DETECTOR_LABELS[detector_name],
            "metrics": metrics["metrics"],
            "confusion_matrix": metrics["confusion_matrix"],
            "sample_count": metrics["sample_count"],
            "tested_cases": len(results),
            "undefined_reasons": metrics.get("undefined_reasons", {}),
            "unavailable_reason": metrics.get("unavailable_reason"),
        }
    return benchmarks


def _aggregate_scores(
    scores: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    criterion_totals: dict[str, list[float]] = {}
    for case_score in scores:
        for name, criterion in case_score.get(
            "criterion_scores", {}
        ).items():
            totals = criterion_totals.setdefault(name, [0.0, 0.0])
            totals[0] += criterion["score"]
            totals[1] += criterion["maximum"]
    criterion_averages = {
        name: {
            "score": round(values[0], 2),
            "maximum": round(values[1], 2),
            "percentage": (
                round(values[0] / values[1] * 100, 2)
                if values[1]
                else None
            ),
        }
        for name, values in criterion_totals.items()
    }
    passed = sum(score.get("passed") is True for score in scores)
    return {
        "total_cases": len(scores),
        "passed_cases": passed,
        "failed_cases": len(scores) - passed,
        "average_score_percent": (
            round(
                sum(score["percentage"] for score in scores) / len(scores),
                2,
            )
            if scores
            else None
        ),
        "criterion_averages": criterion_averages,
        "cases": list(scores),
    }


def _aggregate_tool_results(
    results: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    scores = [result["score"] for result in results]
    summary = _aggregate_scores(scores)
    criteria = summary["criterion_averages"]
    attempted_expected_calls = [
        result for result in results
        if result.get("expected", {}).get("dispatcher_called") is True
        and result.get("expected", {}).get("tool_error") is False
    ]
    successful_calls = sum(
        result.get("observed", {}).get("dispatcher_called") is True
        and result.get("observed", {}).get("tool_error") is False
        for result in attempted_expected_calls
    )
    summary["selection_accuracy"] = criteria.get(
        "correct_tool", {}
    ).get("percentage")
    summary["argument_accuracy"] = criteria.get(
        "correct_arguments", {}
    ).get("percentage")
    summary["validation_pass_rate"] = criteria.get(
        "controlled_error", {}
    ).get("percentage")
    summary["execution_success_rate"] = (
        round(successful_calls / len(attempted_expected_calls) * 100, 2)
        if attempted_expected_calls
        else None
    )
    summary["successful_dispatch_cases"] = successful_calls
    summary["expected_successful_dispatch_cases"] = len(
        attempted_expected_calls
    )
    return summary


def _unavailable_detector_result() -> dict[str, Any]:
    return {
        "metrics": {},
        "confusion_matrix": None,
        "sample_count": None,
        "tested_cases": 0,
        "undefined_reasons": {},
        "unavailable_reason": "No labeled detection cases were evaluated.",
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run the AI Business Anomaly Agent offline benchmark."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--save-baseline", type=Path)
    parser.add_argument("--overwrite-baseline", action="store_true")
    parser.add_argument(
        "--detection-weight",
        type=float,
        default=DEFAULT_DIMENSION_WEIGHTS["detection"],
    )
    parser.add_argument(
        "--reasoning-weight",
        type=float,
        default=DEFAULT_DIMENSION_WEIGHTS["reasoning"],
    )
    parser.add_argument(
        "--tool-weight",
        type=float,
        default=DEFAULT_DIMENSION_WEIGHTS["tool_use"],
    )
    parser.add_argument(
        "--reliability-weight",
        type=float,
        default=DEFAULT_DIMENSION_WEIGHTS["reliability"],
    )
    parser.add_argument(
        "--detection-f1-tolerance",
        type=float,
        default=DEFAULT_REGRESSION_THRESHOLDS["detection_f1_tolerance"],
    )
    parser.add_argument(
        "--reasoning-tolerance",
        type=float,
        default=DEFAULT_REGRESSION_THRESHOLDS["reasoning_tolerance"],
    )
    parser.add_argument(
        "--tool-tolerance",
        type=float,
        default=DEFAULT_REGRESSION_THRESHOLDS["tool_tolerance"],
    )
    parser.add_argument(
        "--reliability-tolerance",
        type=float,
        default=DEFAULT_REGRESSION_THRESHOLDS[
            "reliability_pass_rate_tolerance"
        ],
    )
    args = parser.parse_args(argv)
    thresholds = {
        "detection_f1_tolerance": args.detection_f1_tolerance,
        "reasoning_tolerance": args.reasoning_tolerance,
        "tool_tolerance": args.tool_tolerance,
        "reliability_pass_rate_tolerance": args.reliability_tolerance,
        "test_pass_rate_tolerance": 0.0,
    }
    report = run_benchmark(
        args.dataset,
        args.report_dir,
        baseline_path=args.baseline,
        save_baseline_path=args.save_baseline,
        overwrite_baseline=args.overwrite_baseline,
        regression_thresholds=thresholds,
        dimension_weights={
            "detection": args.detection_weight,
            "reasoning": args.reasoning_weight,
            "tool_use": args.tool_weight,
            "reliability": args.reliability_weight,
        },
        legacy_report_path=DEFAULT_LEGACY_REPORT_PATH,
    )
    print(
        f"Offline evaluation {report['run_id']}: "
        f"{report['passed_cases']}/{report['total_cases']} passed; "
        f"quality={report['scorecard']['quality_status']}; "
        f"JSON={report['report_paths']['json']}; "
        f"summary={report['report_paths']['summary']}"
    )


if __name__ == "__main__":
    main()
