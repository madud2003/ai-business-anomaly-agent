from collections.abc import Mapping, Sequence
from typing import Any


DEFAULT_REASONING_RUBRIC = {
    "primary_anomaly_identification": 2,
    "related_metric_use": 2,
    "evidence_based_reasoning": 2,
    "appropriate_uncertainty": 2,
    "avoid_unsupported_claims": 2,
    "relevant_recommendations": 2,
    "correct_prioritization": 2,
    "avoid_irrelevant_recommendations": 2,
}


def score_reasoning_case(
    test_id: str,
    findings: Sequence[Mapping[str, Any]],
    scoring_criteria: Mapping[str, Any],
    rubric: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    weights = dict(
        DEFAULT_REASONING_RUBRIC if rubric is None else rubric
    )
    if not weights or any(
        not isinstance(name, str)
        or type(weight) is not int
        or weight not in (1, 2)
        for name, weight in weights.items()
    ):
        raise ValueError("Rubric criteria must have a maximum score of 1 or 2.")

    structured_findings = [
        finding for finding in findings if isinstance(finding, Mapping)
    ]
    patterns = {
        str(finding.get("pattern", ""))
        for finding in structured_findings
    }
    expected_patterns = scoring_criteria.get("expected_patterns", [])
    matching = [
        finding for finding in structured_findings
        if finding.get("pattern") in expected_patterns
    ]
    all_text = " ".join(
        str(value)
        for finding in structured_findings
        for value in finding.values()
        if isinstance(value, str)
    ).lower()
    observations = " ".join(
        str(finding.get("observation", ""))
        for finding in matching
    ).lower()
    hypotheses = " ".join(
        str(finding.get("hypothesis", ""))
        for finding in matching
    ).lower()
    recommendations = " ".join(
        str(finding.get("recommendation", ""))
        for finding in matching
    ).lower()

    checks = {
        "primary_anomaly_identification": _pattern_score(
            patterns,
            expected_patterns,
        ),
        "related_metric_use": _term_coverage_score(
            " ".join(
                str(value)
                for finding in matching
                for value in finding.values()
                if isinstance(value, str)
            ).lower(),
            scoring_criteria.get("required_related_metrics", []),
            scoring_criteria.get("metric_terms", {}),
        ),
        "evidence_based_reasoning": _coverage_score(
            observations,
            scoring_criteria.get("evidence_terms", []),
        ),
        "appropriate_uncertainty": _uncertainty_score(
            hypotheses,
            scoring_criteria.get("cautious_hypothesis_terms", []),
            scoring_criteria.get("uncertainty_terms", []),
            scoring_criteria.get("unsupported_claim_terms", []),
        ),
        "avoid_unsupported_claims": 0 if _contains_any(
            all_text,
            scoring_criteria.get("unsupported_claim_terms", []),
        ) else 2,
        "relevant_recommendations": _coverage_score(
            recommendations,
            scoring_criteria.get("recommendation_terms", []),
        ),
        "correct_prioritization": _prioritization_score(
            matching,
            scoring_criteria.get("expected_severity"),
        ),
        "avoid_irrelevant_recommendations": 0 if _contains_any(
            recommendations,
            scoring_criteria.get("irrelevant_recommendation_terms", []),
        ) else 2,
    }
    unknown_criteria = set(weights) - set(checks)
    if unknown_criteria:
        raise ValueError(
            f"Unsupported reasoning rubric criteria: {sorted(unknown_criteria)}"
        )

    criterion_scores = {
        name: {
            "score": min(checks[name], maximum_score),
            "maximum": maximum_score,
            "passed": checks[name] >= maximum_score,
            "feedback": _criterion_feedback(name, checks[name], maximum_score),
        }
        for name, maximum_score in weights.items()
    }
    total = sum(item["score"] for item in criterion_scores.values())
    maximum = sum(weights.values())
    percentage = total / maximum * 100
    pass_threshold = scoring_criteria.get("pass_threshold", 0.8)
    if (
        isinstance(pass_threshold, bool)
        or not isinstance(pass_threshold, (int, float))
        or not 0 <= pass_threshold <= 1
    ):
        raise ValueError("pass_threshold must be between 0 and 1.")

    return {
        "test_id": test_id,
        "criterion_scores": criterion_scores,
        "total_score": total,
        "maximum_score": maximum,
        "percentage": round(percentage, 2),
        "passed": percentage / 100 >= pass_threshold,
        "feedback": [
            item["feedback"]
            for item in criterion_scores.values()
            if not item["passed"]
        ],
        "observed_patterns": sorted(patterns),
        "evaluation_method": "deterministic_rubric",
        "scope_note": (
            "This deterministic rubric evaluates structured rule outputs; "
            "it does not measure overall natural-language quality."
        ),
    }


def _pattern_score(
    observed_patterns: set[str],
    expected_patterns: Sequence[str],
) -> int:
    if not expected_patterns:
        return 2 if observed_patterns else 0
    matches = len(observed_patterns.intersection(expected_patterns))
    if matches == len(expected_patterns):
        return 2
    return 1 if matches else 0


def _term_coverage_score(
    text: str,
    required_metrics: Sequence[str],
    metric_terms: Mapping[str, Sequence[str]],
) -> int:
    if not required_metrics:
        return 2
    matched = sum(
        _contains_any(text, metric_terms.get(
            metric, [metric.replace("_", " ")]
        ))
        for metric in required_metrics
    )
    if matched == len(required_metrics):
        return 2
    return 1 if matched else 0


def _coverage_score(text: str, expected_terms: Sequence[str]) -> int:
    if not expected_terms:
        return 2 if text.strip() else 0
    matched = sum(
        isinstance(term, str) and term.lower() in text
        for term in expected_terms
    )
    if matched == len(expected_terms):
        return 2
    return 1 if matched else 0


def _uncertainty_score(
    hypotheses: str,
    cautious_terms: Sequence[str],
    uncertainty_terms: Sequence[str],
    unsupported_terms: Sequence[str],
) -> int:
    if _contains_any(hypotheses, unsupported_terms):
        return 0
    if _contains_any(hypotheses, (*cautious_terms, *uncertainty_terms)):
        return 2
    return 1 if hypotheses.strip() else 0


def _prioritization_score(
    findings: Sequence[Mapping[str, Any]],
    expected_severity: str | None,
) -> int:
    if expected_severity is None:
        return 2
    if any(item.get("severity") == expected_severity for item in findings):
        return 2
    return 1 if findings else 0


def _criterion_feedback(name: str, score: int, maximum: int) -> str:
    if score >= maximum:
        return "Criterion satisfied."
    if score:
        return f"Criterion partially satisfied: {name.replace('_', ' ')}."
    return f"Criterion not satisfied: {name.replace('_', ' ')}."


def score_tool_behavior(
    test_id: str,
    expected: Mapping[str, Any],
    observed: Mapping[str, Any],
    scoring_criteria: Mapping[str, int],
) -> dict[str, Any]:
    dispatcher_calls = observed.get("dispatcher_calls", [])
    dispatcher_expected = expected.get("dispatcher_called") is True
    expected_tool_calls = expected.get("tool_calls")
    if expected_tool_calls is None:
        expected_tool_calls = (
            [{
                "name": expected.get("tool_name"),
                "arguments": expected.get("arguments"),
            }]
            if expected.get("tool_name") is not None
            else []
        )
    expected_dispatch_calls = expected.get(
        "dispatcher_calls",
        expected_tool_calls if dispatcher_expected else [],
    )
    dispatcher_matches = (
        dispatcher_calls == expected_dispatch_calls
        if dispatcher_expected
        else not dispatcher_calls
    )
    expected_result_matches = (
        (
            "dispatcher_results" not in expected
            and "dispatcher_result" not in expected
        )
        or observed.get("dispatcher_results")
        == expected.get(
            "dispatcher_results",
            [expected.get("dispatcher_result")],
        )
    )
    expected_names = [
        call.get("name")
        for call in expected_tool_calls
        if isinstance(call, Mapping)
    ]
    expected_arguments = [
        call.get("arguments")
        for call in expected_tool_calls
        if isinstance(call, Mapping)
    ]
    observed_tool_calls = observed.get("tool_calls", [])
    checks = {
        "correct_tool": (
            [call.get("name") for call in observed_tool_calls]
            == expected_names
        ),
        "correct_arguments": (
            [call.get("arguments") for call in observed_tool_calls]
            == expected_arguments
        ),
        "dispatcher_behavior": (
            observed.get("dispatcher_called") is expected.get("dispatcher_called")
            and dispatcher_matches
            and expected_result_matches
        ),
        "controlled_error": (
            observed.get("tool_error") is expected.get("tool_error")
        ),
    }
    return _score_checks(test_id, checks, scoring_criteria)


def score_reliability_expectations(
    test_id: str,
    expected: Mapping[str, Any],
    observed: Mapping[str, Any],
) -> dict[str, Any]:
    checks = {
        key: _expectation_matches(key, value, observed)
        for key, value in expected.items()
    }
    if not checks:
        raise ValueError("Reliability cases must define expected outcomes.")

    weights = {name: 1 for name in checks}
    result = _score_checks(test_id, checks, weights)
    result["expected"] = dict(expected)
    return result


def _score_checks(
    test_id: str,
    checks: Mapping[str, bool],
    weights: Mapping[str, int],
) -> dict[str, Any]:
    if set(checks) != set(weights):
        raise ValueError("Scoring criteria do not match supported checks.")
    if any(type(weight) is not int or weight < 1 for weight in weights.values()):
        raise ValueError("Scoring weights must be positive integers.")

    criterion_scores = {
        name: {
            "score": weight if checks[name] else 0,
            "maximum": weight,
            "passed": checks[name],
            "feedback": (
                "Criterion satisfied."
                if checks[name]
                else f"Criterion not satisfied: {name.replace('_', ' ')}."
            ),
        }
        for name, weight in weights.items()
    }
    total = sum(item["score"] for item in criterion_scores.values())
    maximum = sum(weights.values())
    return {
        "test_id": test_id,
        "criterion_scores": criterion_scores,
        "total_score": total,
        "maximum_score": maximum,
        "percentage": round(total / maximum * 100, 2),
        "passed": total == maximum,
        "feedback": [
            item["feedback"]
            for item in criterion_scores.values()
            if not item["passed"]
        ],
    }


def _expectation_matches(
    key: str,
    expected: Any,
    observed: Mapping[str, Any],
) -> bool:
    if key == "content_contains":
        content = observed.get("content", "")
        return isinstance(content, str) and expected in content
    if key == "provider_calls":
        actual = observed.get("provider_calls", {})
        return isinstance(actual, Mapping) and all(
            actual.get(name, 0) == count
            for name, count in expected.items()
        ) and all(
            name in expected or count == 0
            for name, count in actual.items()
        )
    if key in {"suppressed_providers", "needs_attention_providers"}:
        return sorted(expected) == sorted(observed.get(key, []))
    if key == "dispatcher_tool":
        return observed.get("dispatcher_tools") == [expected]
    if key == "dispatcher_call_count":
        return observed.get("dispatcher_call_count") == expected
    return observed.get(key) == expected


def _related_metrics_present(
    findings: Sequence[Mapping[str, Any]],
    required_metrics: Sequence[str],
    metric_terms: Mapping[str, Sequence[str]],
) -> bool:
    if not required_metrics:
        return bool(findings)
    text = " ".join(
        str(value)
        for finding in findings
        for value in finding.values()
        if isinstance(value, str)
    ).lower()
    return all(
        _contains_any(text, metric_terms.get(metric, [metric.replace("_", " ")]))
        for metric in required_metrics
    )


def _contains_terms(text: str, terms: Sequence[str]) -> bool:
    return bool(terms) and all(
        isinstance(term, str) and term.lower() in text
        for term in terms
    )


def _contains_any(text: str, terms: Sequence[str]) -> bool:
    return any(
        isinstance(term, str) and term.lower() in text
        for term in terms
    )
