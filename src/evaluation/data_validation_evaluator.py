from collections.abc import Mapping
from typing import Any

import pandas as pd

from src.data_validator import validate_data
from src.evaluation.dataset_loader import EvaluationDatasetError


def evaluate_data_validation_case(
    case: Mapping[str, Any],
) -> dict[str, Any]:
    inputs = case.get("input")
    expected = case.get("expected", {})
    rows = inputs.get("rows") if isinstance(inputs, Mapping) else None
    expected_terms = expected.get("issue_terms", [])
    if not isinstance(rows, list) or not rows or not isinstance(
        expected_terms, list
    ):
        raise EvaluationDatasetError(
            f"Data validation case {case['id']} needs rows and issue_terms."
        )

    issues = validate_data(pd.DataFrame(rows))
    matched = [
        term
        for term in expected_terms
        if any(term.lower() in issue.lower() for issue in issues)
    ]
    passed = set(matched) == set(expected_terms)
    return {
        "test_id": case["id"],
        "category": "data_validation",
        "passed": passed,
        "observed_issues": issues,
        "expected_issue_terms": expected_terms,
        "matched_issue_terms": matched,
        "evaluation_method": "existing_data_validator",
    }
