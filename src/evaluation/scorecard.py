from collections.abc import Mapping
from typing import Any


DEFAULT_DIMENSION_WEIGHTS = {
    "detection": 0.40,
    "reasoning": 0.25,
    "tool_use": 0.20,
    "reliability": 0.15,
}
QUALITY_THRESHOLDS = {
    "Excellent": 90.0,
    "Good": 75.0,
    "Needs improvement": 60.0,
}


def build_quality_scorecard(
    report: Mapping[str, Any],
    dimension_weights: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    weights = dict(
        DEFAULT_DIMENSION_WEIGHTS
        if dimension_weights is None
        else dimension_weights
    )
    if set(weights) != set(DEFAULT_DIMENSION_WEIGHTS):
        raise ValueError(
            "Scorecard weights must define detection, reasoning, tool_use "
            "and reliability."
        )
    if any(
        isinstance(weight, bool)
        or not isinstance(weight, (int, float))
        or weight < 0
        for weight in weights.values()
    ):
        raise ValueError("Scorecard weights must be non-negative numbers.")
    if sum(weights.values()) <= 0:
        raise ValueError("At least one scorecard weight must be positive.")

    dimension_scores = {
        "detection": _detection_score(report),
        "reasoning": _average_score(report.get("reasoning_scores", [])),
        "tool_use": _average_score(
            report.get("tool_evaluation", {}).get("cases", [])
        ),
        "reliability": _average_score(
            report.get("reliability_evaluation", {}).get("cases", [])
        ),
    }
    available = {
        name: score
        for name, score in dimension_scores.items()
        if score is not None
    }
    available_weight = sum(weights[name] for name in available)
    effective_weights = {
        name: (
            weights[name] / available_weight
            if name in available and available_weight
            else 0.0
        )
        for name in weights
    }
    overall_score = (
        sum(
            score * effective_weights[name]
            for name, score in available.items()
        )
        if available
        else None
    )

    total_cases = report.get("total_test_cases", 0)
    passed_cases = report.get("passed_cases", 0)
    pass_rate = (
        passed_cases / total_cases * 100
        if isinstance(total_cases, int) and total_cases > 0
        else None
    )
    critical_failures = sorted(
        result.get("test_id", "unknown")
        for result in report.get("per_test_results", [])
        if result.get("critical") and not result.get("passed")
    )
    if critical_failures:
        status = "Critical"
    elif overall_score is None:
        status = "Unavailable"
    elif overall_score >= QUALITY_THRESHOLDS["Excellent"]:
        status = "Excellent"
    elif overall_score >= QUALITY_THRESHOLDS["Good"]:
        status = "Good"
    elif overall_score >= QUALITY_THRESHOLDS["Needs improvement"]:
        status = "Needs improvement"
    else:
        status = "Critical"

    warnings = []
    unavailable = sorted(set(weights) - set(available))
    if unavailable:
        warnings.append(
            "Unavailable dimensions were excluded and remaining weights "
            "were renormalized: " + ", ".join(unavailable) + "."
        )
    if critical_failures:
        warnings.append(
            "Critical evaluation cases failed; quality status is Critical."
        )

    return {
        "overall_score": (
            round(overall_score, 2) if overall_score is not None else None
        ),
        "dimension_scores": {
            name: (
                round(score, 2) if score is not None else None
            )
            for name, score in dimension_scores.items()
        },
        "configured_weights": weights,
        "effective_weights": {
            name: round(weight, 4)
            for name, weight in effective_weights.items()
        },
        "evaluation_coverage": {
            "available_dimensions": sorted(available),
            "total_dimensions": len(weights),
            "coverage_percent": round(
                len(available) / len(weights) * 100,
                2,
            ),
        },
        "test_pass_rate": (
            round(pass_rate, 2) if pass_rate is not None else None
        ),
        "failed_critical_tests": critical_failures,
        "quality_status": status,
        "thresholds": QUALITY_THRESHOLDS,
        "warnings": warnings,
        "scope_note": (
            "Internal synthetic benchmark score only; it is not an "
            "industry-standard rating or evidence of real-world performance."
        ),
    }


def _detection_score(report: Mapping[str, Any]) -> float | None:
    metrics = (
        report.get("detection_benchmarks", {})
        .get("hybrid", {})
        .get("metrics", {})
    )
    if not metrics:
        metrics = report.get("detection_metrics", {}).get("metrics", {})
    value = metrics.get("f1")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value * 100
    return None


def _average_score(scores: Any) -> float | None:
    if not isinstance(scores, list):
        return None
    values = [
        item.get("percentage")
        for item in scores
        if isinstance(item, Mapping)
        and isinstance(item.get("percentage"), (int, float))
    ]
    return sum(values) / len(values) if values else None
