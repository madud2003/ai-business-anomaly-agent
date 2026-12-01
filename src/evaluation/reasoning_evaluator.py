from collections.abc import Mapping
import math
from typing import Any

import pandas as pd

from src.business_reasoning import analyze_business_patterns
from src.evaluation.dataset_loader import EvaluationDatasetError
from src.evaluation.scoring import score_reasoning_case


METRICS = {
    "revenue",
    "orders",
    "traffic",
    "conversion_rate",
    "marketing_spend",
    "refunds",
}


def evaluate_reasoning_case(case: Mapping[str, Any]) -> dict[str, Any]:
    inputs = case.get("input")
    if not isinstance(inputs, Mapping):
        raise EvaluationDatasetError("Reasoning input must be an object.")
    deviations = inputs.get("metric_deviations")
    if not isinstance(deviations, Mapping) or not deviations:
        raise EvaluationDatasetError(
            "Reasoning input needs metric_deviations."
        )

    records = []
    for metric, deviation in deviations.items():
        if metric not in METRICS:
            raise EvaluationDatasetError(
                f"Unsupported reasoning metric: {metric}."
            )
        if (
            isinstance(deviation, bool)
            or not isinstance(deviation, (int, float))
            or not math.isfinite(deviation)
        ):
            raise EvaluationDatasetError(
                f"Deviation for {metric} must be finite and numeric."
            )
        records.append({
            "metric": metric,
            "percentage_deviation": float(deviation),
        })

    findings = analyze_business_patterns(
        pd.DataFrame(records, columns=["metric", "percentage_deviation"])
    )
    score = score_reasoning_case(
        case["id"],
        findings,
        case["scoring_criteria"],
        rubric=case["scoring_criteria"].get("rubric"),
    )
    return {
        "test_id": case["id"],
        "category": "reasoning",
        "passed": score["passed"],
        "observed_findings": findings,
        "score": score,
    }
