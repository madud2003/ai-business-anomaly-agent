from collections.abc import Mapping
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any


DEFAULT_REGRESSION_THRESHOLDS = {
    "detection_precision_tolerance": 0.02,
    "detection_recall_tolerance": 0.02,
    "detection_f1_tolerance": 0.02,
    "detection_accuracy_tolerance": 0.02,
    "detection_specificity_tolerance": 0.02,
    "detection_false_positive_rate_tolerance": 0.02,
    "reasoning_tolerance": 2.0,
    "tool_tolerance": 2.0,
    "reliability_pass_rate_tolerance": 0.0,
    "test_pass_rate_tolerance": 0.0,
}


def extract_comparable_metrics(report: Mapping[str, Any]) -> dict[str, float | None]:
    detection = (
        report.get("detection_benchmarks", {})
        .get("hybrid", {})
        .get("metrics", {})
    )
    if not detection:
        detection = report.get("detection_metrics", {}).get("metrics", {})
    return {
        "detection_precision": _number(detection.get("precision")),
        "detection_recall": _number(detection.get("recall")),
        "detection_f1": _number(detection.get("f1")),
        "detection_accuracy": _number(detection.get("accuracy")),
        "detection_specificity": _number(detection.get("specificity")),
        "detection_false_positive_rate": _number(
            detection.get("false_positive_rate")
        ),
        "reasoning_score": _number(
            report.get("reasoning_evaluation", {}).get(
                "average_score_percent",
                _average_percent(report.get("reasoning_scores", [])),
            )
        ),
        "tool_score": _number(
            report.get("tool_evaluation", {}).get("average_score_percent")
        ),
        "reliability_pass_rate": _rate(
            report.get("reliability_evaluation", {})
        ),
        "test_pass_rate": _rate(report),
    }


def compare_reports(
    current: Mapping[str, Any],
    baseline: Mapping[str, Any] | None,
    thresholds: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    if baseline is None:
        return {
            "status": "not_compared",
            "baseline_metrics": None,
            "current_metrics": extract_comparable_metrics(current),
            "differences": {},
            "failed_checks": [],
            "warnings": ["No evaluation baseline was supplied."],
        }

    config = dict(DEFAULT_REGRESSION_THRESHOLDS)
    if thresholds:
        unknown = set(thresholds) - set(config)
        if unknown:
            raise ValueError(
                f"Unknown regression thresholds: {sorted(unknown)}"
            )
        config.update(thresholds)
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or value < 0
        for value in config.values()
    ):
        raise ValueError("Regression thresholds must be non-negative numbers.")

    current_metrics = extract_comparable_metrics(current)
    baseline_metrics = (
        baseline.get("metrics")
        if isinstance(baseline.get("metrics"), Mapping)
        else extract_comparable_metrics(baseline)
    )
    tolerances = {
        "detection_precision": config["detection_precision_tolerance"],
        "detection_recall": config["detection_recall_tolerance"],
        "detection_f1": config["detection_f1_tolerance"],
        "detection_accuracy": config["detection_accuracy_tolerance"],
        "detection_specificity": config["detection_specificity_tolerance"],
        "detection_false_positive_rate": config[
            "detection_false_positive_rate_tolerance"
        ],
        "reasoning_score": config["reasoning_tolerance"],
        "tool_score": config["tool_tolerance"],
        "reliability_pass_rate": config[
            "reliability_pass_rate_tolerance"
        ],
        "test_pass_rate": config["test_pass_rate_tolerance"],
    }
    differences = {}
    failed_checks = []
    warnings = []
    improvements = []

    for metric, tolerance in tolerances.items():
        old = _number(baseline_metrics.get(metric))
        new = current_metrics.get(metric)
        delta = new - old if old is not None and new is not None else None
        differences[metric] = {
            "baseline": old,
            "current": new,
            "delta": round(delta, 6) if delta is not None else None,
            "allowed_decrease": tolerance,
        }
        if delta is None:
            warnings.append(f"{metric} could not be compared.")
        elif (
            delta > tolerance
            if metric == "detection_false_positive_rate"
            else delta < -tolerance
        ):
            failed_checks.append({
                "metric": metric,
                "baseline": old,
                "current": new,
                "delta": round(delta, 6),
                "allowed_decrease": tolerance,
            })
        elif (
            delta < -tolerance
            if metric == "detection_false_positive_rate"
            else delta > tolerance
        ):
            improvements.append(metric)

    critical_failures = [
        case.get("test_id", "unknown")
        for case in current.get("per_test_results", [])
        if case.get("critical") and not case.get("passed")
    ]
    if critical_failures:
        failed_checks.append({
            "metric": "critical_cases",
            "failed_test_ids": sorted(critical_failures),
        })

    if failed_checks:
        status = "regression"
    elif improvements:
        status = "improved"
    else:
        status = "no_regression"
    return {
        "status": status,
        "baseline_metrics": dict(baseline_metrics),
        "current_metrics": current_metrics,
        "differences": differences,
        "failed_checks": failed_checks,
        "warnings": warnings,
        "improvements": improvements,
        "critical_failures": sorted(critical_failures),
        "thresholds": config,
    }


def load_baseline(path: str | Path) -> dict[str, Any]:
    baseline_path = Path(path)
    try:
        with baseline_path.open(encoding="utf-8") as file:
            baseline = json.load(file)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Unable to load evaluation baseline: {path}") from error
    if not isinstance(baseline, dict) or not isinstance(
        baseline.get("metrics"), Mapping
    ):
        raise ValueError("Evaluation baseline has an invalid structure.")
    return baseline


def save_baseline(
    report: Mapping[str, Any],
    path: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    baseline_path = Path(path)
    if baseline_path.exists() and not overwrite:
        raise FileExistsError(
            f"Baseline already exists: {baseline_path}; pass overwrite=True "
            "to replace it explicitly."
        )
    baseline_path.parent.mkdir(parents=True, exist_ok=True)
    baseline = {
        "baseline_name": baseline_path.stem,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "run_id": report.get("run_id"),
        "metrics": extract_comparable_metrics(report),
        "source_report": {
            "dataset_version": report.get("dataset_version"),
            "overall_score": report.get("scorecard", {}).get(
                "overall_score"
            ),
        },
    }
    with baseline_path.open("w", encoding="utf-8") as file:
        json.dump(baseline, file, indent=2, ensure_ascii=False)
        file.write("\n")
    return baseline_path


def _rate(summary: Mapping[str, Any]) -> float | None:
    total = summary.get("total_cases", summary.get("total_test_cases"))
    passed = summary.get("passed_cases")
    if (
        isinstance(total, int)
        and not isinstance(total, bool)
        and total > 0
        and isinstance(passed, int)
        and not isinstance(passed, bool)
    ):
        return passed / total * 100
    if (
        isinstance(summary.get("total_test_cases"), int)
        and summary["total_test_cases"] > 0
        and isinstance(summary.get("passed_cases"), int)
    ):
        return summary["passed_cases"] / summary["total_test_cases"] * 100
    return None


def _average_percent(scores: Any) -> float | None:
    if not isinstance(scores, list):
        return None
    values = [
        item.get("percentage")
        for item in scores
        if isinstance(item, Mapping)
        and isinstance(item.get("percentage"), (int, float))
    ]
    return sum(values) / len(values) if values else None


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)
